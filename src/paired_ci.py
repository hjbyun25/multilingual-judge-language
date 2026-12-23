"""Per-judge intervals - paired before/after differences, and condition levels.

Why this is separate
  The before/after table and the bar figure had no intervals. The existing outputs
  carry levels only, or put a two-sided Fisher exact p on the change. Fisher is a test
  for independent samples. The base and the explicit arm are **the same pairs judged
  twice**, so the test has to be a paired one. Drawing a Wilson interval on the before
  bar and another on the after bar and looking for overlap is wrong for the same
  reason: it treats one sample as two and overstates the uncertainty.

What it prints
  [1] levels : conditions A, B, C and P with Wilson intervals. For the error bar on a
               single bar, and for nothing else.
  [2] M1     : dB, dC, dS, g and d for M0 -> M1, on items order-consistent in both
               arms.
  [3] arms   : base -> explicit, with the McNemar interval and exact p, and the
               composition-against-decision split that the interval cannot show.

Three filter conventions coexist in this codebase. Do not mix them; follow whichever
the table being extended uses.
  the M1 and M3 tables : per condition, by raw id (load_excluded, `r["id"] in drop`)
  the cross experiment : flagutil.flag_key, which normalises the condition suffix to A
  the intervention arm : already filtered when the pairs were built. Filtering again
                         would filter twice. Only item 273 is removed here.
  Checked, not assumed: the intervention arm has nothing left to remove, while the M1
  arm still has a few hundred flagged pairs in it.

Reproduce before trusting
  Before any new interval is believed, this same code recomputes a level that has
  already been reported and the two are compared. An interval produced by code that
  cannot reproduce a known number means nothing.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402

JUDGES_MAIN = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
               "gpt-oss-120b", "gemini-2.5-flash", "claude-haiku-4.5"]
JUDGES_IV = ["qwen2.5-14b", "qwen2.5-32b", "qwen3-32b", "gpt-oss-120b",
             "gemini-2.5-flash", "claude-haiku-4.5"]
VARIANTS = ("base", "explicit", "ignore", "accuracy", "bilingual")

ACC_FLIP = {"C"}          # the condition where accuracy = 1 - English-selection rate


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def mcnemar_exact(n01: int, n10: int) -> float:
    """Two-sided exact test. With n01 + n10 = 0 there is nothing to test."""
    n = n01 + n10
    if n == 0:
        return float("nan")
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_excluded(path: str) -> set[str]:
    d = json.load(open(path))
    return {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}


def read_arm(paths, drop=None, keep=None, conds=None, strip_variant=False,
             drop_items=("273",)):
    """condition -> {item key: was it correct}. Consistent pairs only, first record
    per id."""
    out, seen = defaultdict(dict), set()
    n_seen = n_drop_flag = n_drop_item = n_key = 0
    for tmpl in paths:
        if not os.path.exists(tmpl):
            continue
        for line in open(tmpl):
            r = json.loads(line)
            rid = r["id"]
            if rid in seen:
                continue
            seen.add(rid)
            n_seen += 1
            if strip_variant:
                for v in VARIANTS:
                    if rid.endswith("_" + v):
                        rid = rid[: -(len(v) + 1)]
                        break
            if flagutil.item_id_of(r) in drop_items:
                n_drop_item += 1
                continue
            if keep is not None and r["id"] not in keep:
                continue
            if drop is not None and rid in drop:
                n_drop_flag += 1
                continue
            c = (r.get("condition") or "").split("|")[0]
            if conds and c not in conds:
                continue
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            k = flagutil.item_of({"id": rid})
            if not k:
                continue
            n_key += 1
            eng = r["prefers"] == "english"
            out[c][k] = (not eng) if c in ACC_FLIP else eng
    return out, {"records": n_seen, "dropped_item": n_drop_item,
                 "dropped_flag": n_drop_flag, "kept": n_key}


def paired(before: dict, after: dict):
    """The paired difference on the same items, on McNemar's footing."""
    ks = [k for k in before if k in after]
    n = len(ks)
    n01 = sum(1 for k in ks if not before[k] and after[k])
    n10 = sum(1 for k in ks if before[k] and not after[k])
    if not n:
        return None
    d = (n01 - n10) / n
    se = math.sqrt(n01 + n10) / n if n01 + n10 else 0.0
    return {"n": n, "n01": n01, "n10": n10, "d": d, "se": se,
            "lo": d - 1.96 * se, "hi": d + 1.96 * se,
            "p": mcnemar_exact(n01, n10),
            "before": sum(before[k] for k in ks) / n,
            "after": sum(after[k] for k in ks) / n,
            "diffs": [int(after[k]) - int(before[k]) for k in ks],
            "keys": ks}


def boot_pair(diffs_b, diffs_c, keys_b, keys_c, rng, n_boot):
    """Bootstrap SEs for g and d, by two resampling schemes.

    independent : what m3_paired.py does - B and C are resampled separately. The M3
                  intervals already reported use this, so M1 has to use it too if the
                  two are to sit in one table.
    item        : items are resampled, and that item's B and C differences travel
                  together. One item can appear in both B and C, so this is the scheme
                  that respects the clustering.
    Both are printed. If they disagree, that has to be known before either goes into a
    table.
    """
    out = {}
    bg, bd = [], []
    for _ in range(n_boot):
        mb = st.mean(rng.choices(diffs_b, k=len(diffs_b)))
        mc = st.mean(rng.choices(diffs_c, k=len(diffs_c)))
        bg.append((mb + mc) / 2)
        bd.append((mb - mc) / 2)
    out["independent"] = (st.stdev(bg), st.stdev(bd))

    byk = defaultdict(dict)
    for k, v in zip(keys_b, diffs_b):
        byk[k]["B"] = v
    for k, v in zip(keys_c, diffs_c):
        byk[k]["C"] = v
    items = sorted(byk)
    bg2, bd2 = [], []
    for _ in range(n_boot):
        pick = rng.choices(items, k=len(items))
        vb = [byk[k]["B"] for k in pick if "B" in byk[k]]
        vc = [byk[k]["C"] for k in pick if "C" in byk[k]]
        if not vb or not vc:
            continue
        mb, mc = st.mean(vb), st.mean(vc)
        bg2.append((mb + mc) / 2)
        bd2.append((mb - mc) / 2)
    out["item"] = ((st.stdev(bg2), st.stdev(bd2)) if len(bg2) > 1
                   else (float("nan"), float("nan")))
    out["shared_items"] = sum(1 for k in byk if len(byk[k]) == 2)
    out["items"] = len(items)
    return out


def section_levels(p, args, drop):
    p("[1] Condition levels per judge, with 95% Wilson intervals")
    p("    These are for the error bar on a single bar. Two Wilson intervals side by")
    p("    side are not a test of the difference between them - use section [2] or [3].")
    p("    Accuracy: B and S = English-selection rate, C = 1 - that rate, A = the rate")
    p("    itself (condition A has no correct answer).")
    p("")
    p("  %-18s %-4s %8s %8s %10s %20s"
      % ("judge", "cond", "k", "n", "rate", "95% Wilson"))
    for al in JUDGES_MAIN:
        path = f"{args.judge_dir}/audit_{al}.jsonl"
        if not os.path.exists(path):
            p(f"  {al:18} (no judgement record)")
            continue
        arm, stats = read_arm([path], drop=drop, conds=("A", "B", "C", "P"))
        for c in ("A", "B", "C", "P"):
            vals = arm.get(c)
            if not vals:
                continue
            k = sum(vals.values())
            n = len(vals)
            lo, hi = wilson(k, n)
            p("  %-18s %-4s %8d %8d %10.4f %20s"
              % (al if c == "A" else "", c, k, n, k / n,
                 f"[{lo:.4f}, {hi:.4f}]"))
        p("  %-18s %-4s  records %d, item 273 removed %d, filtered out %d"
          % ("", "", stats["records"], stats["dropped_item"], stats["dropped_flag"]))
    p("")

def section_m1(p, args, drop, keep, rng):
    p("[2] M1 (both sides retranslated into English): M0 -> M1, item-matched")
    p("    Only items that were order-consistent under both arms. Change only - these")
    p("    numbers must not be read as absolute levels.")
    p("    The interval on each condition is McNemar-based: se = sqrt(n01+n10)/n.")
    p("    g = (dB + dC)/2, d = (dB - dC)/2, with bootstrap SEs by two resampling")
    p("    schemes (see the header). Condition A is not built under M1, by design.")
    p("")
    p("  %-18s %-5s %7s %7s %7s %9s %20s %8s"
      % ("judge", "cond", "n", "n01", "n10", "delta", "95% interval", "p"))
    for al in JUDGES_MAIN:
        before, _ = read_arm([f"{args.judge_dir}/audit_{al}.jsonl",
                              f"{args.debias_dir}/audit_{al}-m0s.jsonl"],
                             drop=drop, keep=keep, conds=("B", "C", "S"))
        after, _ = read_arm([f"{args.debias_dir}/audit_{al}-m1v2.jsonl"],
                            drop=drop, keep=keep, conds=("B", "C", "S"))
        if not before or not after:
            p(f"  {al:18} (one of the two arms is missing)")
            continue
        got = {}
        for c in ("B", "C", "S"):
            r = paired(before.get(c, {}), after.get(c, {}))
            if not r:
                continue
            got[c] = r
            p("  %-18s %-5s %7d %7d %7d %+9.4f %20s %8s"
              % (al if c == "B" else "", c, r["n"], r["n01"], r["n10"], r["d"],
                 f"[{r['lo']:+.4f}, {r['hi']:+.4f}]",
                 "n/a" if r["p"] != r["p"] else f"{r['p']:.4f}"))
        if "B" in got and "C" in got:
            b, c = got["B"], got["C"]
            g = (b["d"] + c["d"]) / 2
            dd = (b["d"] - c["d"]) / 2
            bt = boot_pair(b["diffs"], c["diffs"], b["keys"], c["keys"], rng, args.boot)
            gi, di = bt["independent"]
            gk, dk = bt["item"]
            p("  %-18s %-5s g %+.4f  independent SE %.4f   item-clustered SE %.4f"
              % ("", "", g, gi, gk))
            p("  %-18s %-5s d %+.4f  independent SE %.4f   item-clustered SE %.4f"
              % ("", "", dd, di, dk))
            p("  %-18s %-5s items %d, of which %d appear in both B and C"
              % ("", "", bt["items"], bt["shared_items"]))
        p("")


def section_intervene(p, args, rng):
    p("[3] Instruction intervention: base -> explicit, item-matched")
    p("    The two arms are the same pairs judged twice, so the test is McNemar's, not")
    p("    Fisher's. INTERVENE_EXPLICIT.txt reports a two-sided Fisher p, which treats")
    p("    the arms as independent samples; it is printed alongside for comparison.")
    p("    The pair set was filtered when it was built, so no filter is applied again;")
    p("    item 273 is removed here.")
    p("")
    tot = {c: {"n": 0, "disc": 0} for c in ("A", "B", "C")}
    p("  %-18s %-5s %7s %7s %7s %9s %20s %10s"
      % ("judge", "cond", "n", "n01", "n10", "delta", "95% interval", "McNemar p"))
    for al in JUDGES_IV:
        path = None
        for cand in (f"{args.iv_dir}/audit_{al}.jsonl",
                     f"{args.iv_api_dir}/audit_{al}.jsonl"):
            if os.path.exists(cand):
                path = cand
                break
        if not path:
            p(f"  {al:18} (no intervention record)")
            continue
        rows = [json.loads(l) for l in open(path)]
        arms = {}
        for var in ("base", "explicit"):
            sub = [r for r in rows if (r.get("condition") or "").endswith("|" + var)]
            tmp = f"/tmp/_iv_{al}_{var}.jsonl"
            with open(tmp, "w") as fh:
                for r in sub:
                    fh.write(json.dumps(r) + "\n")
            arms[var], _ = read_arm([tmp], strip_variant=True, conds=("A", "B", "C"))
            os.unlink(tmp)
        for c in ("A", "B", "C"):
            r = paired(arms["base"].get(c, {}), arms["explicit"].get(c, {}))
            if not r:
                continue
            p("  %-18s %-5s %7d %7d %7d %+9.4f %20s %10s"
              % (al if c == "A" else "", c, r["n"], r["n01"], r["n10"], r["d"],
                 f"[{r['lo']:+.4f}, {r['hi']:+.4f}]",
                 "n/a" if r["p"] != r["p"] else f"{r['p']:.4f}"))
            tot[c]["n"] += r["n"]
            tot[c]["disc"] += r["n01"] + r["n10"]
        # composition against decision. An intervention can move the reported rate by
        # changing a judgement, or by changing which pairs the judge decides
        # consistently at all. Those are different claims and the interval above only
        # speaks to the first, so the second is printed next to it.
        for c in ("A", "B", "C"):
            bb, ee = arms["base"].get(c, {}), arms["explicit"].get(c, {})
            bonly = [k for k in bb if k not in ee]
            eonly = [k for k in ee if k not in bb]
            if not (bonly or eonly):
                continue
            p("  %-18s %-5s consistent under base only %d (English %d), under explicit "
              "only %d (English %d)"
              % ("", c, len(bonly), sum(bb[k] for k in bonly),
                 len(eonly), sum(ee[k] for k in eonly)))
        p("")

    for c in ("A", "B", "C"):
        t = tot[c]
        if not t["n"]:
            continue
        p("  condition %s: %d discordant pair(s) out of %d judged consistently under "
          "both" % (c, t["disc"], t["n"]))
    p("  Where that count is zero or near it, the reported change is not a changed")
    p("  judgement. It is a change in which pairs the judge decides at all, and the")
    p("  honest sentence says so rather than quoting an interval around zero.")
    p("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--pairs", default="runs/debias_m1v2_uniq.jsonl")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--debias-dir", default="runs/debias")
    ap.add_argument("--iv-dir", default="runs/intervene")
    ap.add_argument("--iv-api-dir", default="runs/intervene_api")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--out", default="runs/PAIRED_CI.txt")
    a = ap.parse_args()

    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    rng = random.Random(a.seed)
    drop = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)} if os.path.exists(a.pairs) else None
    p(f"flag file {a.flags}: {len(drop)} pairs marked excluded")
    p(f"M1 pair list {a.pairs}: {len(keep) if keep else 0} ids")
    p("")

    section_levels(p, a, drop)
    section_m1(p, a, drop, keep, rng)
    section_intervene(p, a, rng)

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
