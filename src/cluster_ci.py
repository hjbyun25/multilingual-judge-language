"""Item-clustered bootstrap intervals for the condition levels and the cross arms.

Why the cluster is the item
  The two thousand condition-A pairs are not two thousand independent observations.
  They are 120 source items, each repeated in up to 23 languages, and one item's 23
  pairs share their content. An interval that treats pairs as independent is narrower
  than the data supports. The cluster is the **item id**, not the language.

  The bootstrap in m3_paired.py resamples flagutil.item_of, which is (language, item).
  Within one condition that is the same thing as one pair, so it carries no clustering.
  That was enough for a difference; it is not enough for the interval on a level.

What it prints
  [1] conditions A, B, C and P per judge, with the clustered interval and the Wilson
      interval side by side so the difference in width is visible.
  [2] the English-selection rate averaged over the two presentation orders, with a
      disagreeing pair counted as 0.5. This answers the objection that aggregating
      over order-consistent pairs only is a selection of pairs. Two rules for an
      order that did not parse are reported side by side.
  [3] the **absolute difference** between English and each third language, per judge,
      with a clustered interval.
  [4] the pivot design, where the source text is French, broken out by target
      language.

Reading it
  The intervals in [1] are the error on one bar. Overlap between two of them is not a
  test of the difference between them; paired_ci.py has that.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402

SKIP_ALIAS = ("_cross", "_x3", "_sw10x", "-sw10", "-s0", "-s1")
ACC_FLIP = {"C"}


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def cluster_ci(by_item: dict[str, list[float]], rng, n_boot, lo=2.5, hi=97.5):
    """Resample items with replacement and take the percentile interval of the rate.

    by_item maps an item id to the values that item contributes (0, 1, or 0.5). An
    item's values are drawn together, which is what makes this clustered.
    """
    items = list(by_item)
    if not items:
        return float("nan"), float("nan"), 0, 0
    flat = [v for vs in by_item.values() for v in vs]
    point = sum(flat) / len(flat)
    draws = []
    for _ in range(n_boot):
        s = c = 0.0
        for it in rng.choices(items, k=len(items)):
            vs = by_item[it]
            s += sum(vs)
            c += len(vs)
        if c:
            draws.append(s / c)
    draws.sort()
    def pct(q):
        if not draws:
            return float("nan")
        i = min(len(draws) - 1, max(0, int(round(q / 100 * (len(draws) - 1)))))
        return draws[i]
    return pct(lo), pct(hi), point, len(items)


def judges_main(root: Path):
    out = {}
    for d in ("server_backup/judges", "runs/judges"):
        q = root / d
        if not q.exists():
            continue
        for f in sorted(q.glob("audit_*.jsonl")):
            al = os.path.basename(f)[6:-6]
            if any(x in al for x in SKIP_ALIAS):
                continue
            out.setdefault(al, f)
    return out


def read_main(path, drop, conds=("A", "B", "C", "P"), drop_items=("273",)):
    """condition -> item id -> [was it correct]. Order-consistent pairs only, and the
    two per-order votes alongside, for the both-orders average."""
    cons = defaultdict(lambda: defaultdict(list))
    both = defaultdict(lambda: defaultdict(list))   # for the order average, 0.5 if split
    seen = set()
    n_unparsed = 0
    for line in open(path):
        r = json.loads(line)
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        c = r.get("condition")
        if c not in conds:
            continue
        iid = flagutil.item_id_of(r)
        if iid in drop_items or iid is None:
            continue
        if r["id"] in drop:
            continue
        if r.get("consistent") and r.get("prefers") is not None:
            eng = r["prefers"] == "english"
            cons[c][iid].append(float((not eng) if c in ACC_FLIP else eng))
        te, et = r.get("vote_te"), r.get("vote_et")
        vals = []
        for v in (te, et):
            if v is None:
                n_unparsed += 1
                vals.append(None)
            else:
                vals.append(1.0 if v == "english" else 0.0)
        both[c][iid].append(tuple(vals))
    return cons, both, n_unparsed


def section_levels(p, judges, drop, rng, n_boot):
    p("[1] Condition levels per judge: item-clustered bootstrap against Wilson")
    p("    The cluster is the source item, not the pair. One item appears in up to 23")
    p("    languages and those pairs share their content, so a pair-level interval is")
    p("    too narrow. The Wilson column is printed to show by how much.")
    p("    This is the error on one bar. Two intervals overlapping is not a test of")
    p("    the difference between them; paired_ci.py has that.")
    p("")
    p("  %-22s %-4s %7s %6s %8s %21s %21s %6s"
      % ("judge", "cond", "n", "items", "rate", "95% cluster", "95% Wilson", "wider"))
    widths = []
    for al, path in judges.items():
        cons, _, _ = read_main(path, drop)
        first = True
        for c in ("A", "B", "C", "P"):
            by = cons.get(c)
            if not by:
                continue
            flat = [v for vs in by.values() for v in vs]
            n = len(flat)
            k = int(round(sum(flat)))
            lo, hi, point, n_it = cluster_ci(by, rng, n_boot)
            wlo, whi = wilson(k, n)
            ratio = (hi - lo) / (whi - wlo) if whi > wlo else float("nan")
            # A percentile bootstrap on a handful of positive observations is
            # degenerate and can come out narrower than Wilson. Where that happens the
            # cluster interval is not the one to report; the cell is marked.
            mark = " *" if ratio == ratio and ratio < 1.0 else ""
            p("  %-22s %-4s %7d %6d %8.4f %21s %21s %6s%s"
              % (al if first else "", c, n, n_it, point,
                 f"[{lo:.4f}, {hi:.4f}]", f"[{wlo:.4f}, {whi:.4f}]",
                 f"{ratio:.1f}x", mark))
            first = False
            widths.append((ratio, al, c))
    if widths:
        rs = sorted(r for r, _, _ in widths if r == r)
        a_only = [r for r, _, c in widths if c == "A" and r == r]
        p("")
        p("  Width against Wilson: %.1fx to %.1fx, median %.1fx over %d cells."
          % (min(rs), max(rs), rs[len(rs) // 2], len(rs)))
        if a_only:
            p("  Condition A alone: %.1fx to %.1fx. The headline quantity is the one the"
              % (min(a_only), max(a_only)))
            p("  clustering costs least, because one item contributes at most one pair")
            p("  per language and condition A is where the rates are smallest.")
        narrow = [(r, al, c) for r, al, c in widths if r == r and r < 1.0]
        if narrow:
            p("  * %d cell(s) came out narrower than Wilson: %s. Each has only a few"
              % (len(narrow), ", ".join(f"{al} {c}" for _, al, c in narrow)))
            p("    positive observations, which makes the percentile bootstrap")
            p("    degenerate. Report the Wilson interval for those, not this one.")
    p("")


def section_both_orders(p, judges, drop, rng, n_boot):
    p("[2] English-selection rate averaged over the two presentation orders")
    p("    A pair contributes the mean of its two orders, so a pair whose two")
    p("    judgements disagree contributes 0.5 instead of being dropped. This answers")
    p("    the objection that consistency-only aggregation selects pairs.")
    p("    Two rules for an order that did not parse, reported side by side:")
    p("      drop  - the pair is left out when either order failed to parse")
    p("      half  - a failed order contributes 0.5, as the format-axis table does")
    p("")
    p("  %-22s %-4s %7s %8s %21s %8s %21s"
      % ("judge", "cond", "pairs", "drop", "95% cluster", "half", "95% cluster"))
    tops = []
    for al, path in judges.items():
        _, both, _ = read_main(path, drop)
        first = True
        for c in ("A", "B", "C", "P"):
            by = both.get(c)
            if not by:
                continue
            d_by, h_by = defaultdict(list), defaultdict(list)
            for iid, pairs in by.items():
                for te, et in pairs:
                    if te is not None and et is not None:
                        v = (te + et) / 2
                        d_by[iid].append(1 - v if c in ACC_FLIP else v)
                    vh = ((0.5 if te is None else te) + (0.5 if et is None else et)) / 2
                    h_by[iid].append(1 - vh if c in ACC_FLIP else vh)
            dlo, dhi, dpt, _ = cluster_ci(d_by, rng, n_boot)
            hlo, hhi, hpt, _ = cluster_ci(h_by, rng, n_boot)
            npairs = sum(len(v) for v in h_by.values())
            p("  %-22s %-4s %7d %8.4f %21s %8.4f %21s"
              % (al if first else "", c, npairs, dpt,
                 f"[{dlo:.4f}, {dhi:.4f}]", hpt, f"[{hlo:.4f}, {hhi:.4f}]"))
            if c == "A":
                tops.append((hhi, al))
            first = False
    if tops:
        below = [t for t in tops if t[0] < 0.5]
        worst = max(tops)
        p("")
        p("  Condition A, averaged over both orders with a disagreeing pair counted as")
        p("  0.5: the interval lies entirely below 0.5 for %d of %d judges. The highest"
          % (len(below), len(tops)))
        p("  upper bound is %.4f (%s)." % (worst[0], worst[1]))
        p("  The judges nearest 0.5 are the ones that cannot judge: condition A at 0.5")
        p("  is what answering at random produces, and those judges sit near 0.5 on")
        p("  every condition. Read this column next to the accuracy column.")
    p("")

def section_third_language(p, rng, n_boot):
    """English against each third language. Arm paths, the filter and the condition
    names are imported from x3_final rather than restated here."""
    import x3_final as X

    p("[3] English against each third language: absolute difference, item-clustered")
    p("    The paper reports a ratio on a single-arm denominator. A clustered interval")
    p("    needs the same items in both arms, so the difference below is item-matched")
    p("    and the single-arm rates are printed beside it as the reference. The two")
    p("    sit on different footings and must not be read as one number.")
    p("    Arm paths, the contamination filter and the item-273 rule come from")
    p("    x3_final.py, imported rather than restated.")
    p("")
    excl, flags = X.excluded_set()
    p("  %-18s %-10s %9s %9s %7s %10s %21s"
      % ("judge", "against", "English", "other", "items", "difference", "95% cluster"))
    cells = []
    for al in X.JUDGES:
        first = True
        en_path = X.SRC["X0"].get(al)
        if not en_path or not os.path.exists(en_path):
            p(f"  {al:18} (no English arm)")
            continue
        en, _, _ = X.rows(en_path, "X0", excl, flags)
        for arm, label in (("X3a", "French"), ("X3b", "Russian")):
            path = X.SRC[arm].get(al)
            if not path or not os.path.exists(path):
                continue
            other, _, _ = X.rows(path, arm, excl, flags)
            keys = [k for k in en if k in other]
            if not keys:
                continue
            by = defaultdict(list)
            for k in keys:
                iid = flagutil.item_id_of({"id": k + "_A"})
                by[iid].append(float(en[k]) - float(other[k]))
            lo, hi, point, n_it = cluster_ci(by, rng, n_boot)
            p("  %-18s %-10s %9.4f %9.4f %7d %+10.4f %21s"
              % (al if first else "", label,
                 sum(en[k] for k in keys) / len(keys),
                 sum(other[k] for k in keys) / len(keys),
                 n_it, point, f"[{lo:+.4f}, {hi:+.4f}]"))
            cells.append((point, lo, hi))
            first = False
    if cells:
        pos = sum(1 for pt, _, _ in cells if pt > 0)
        clear = sum(1 for _, lo, _ in cells if lo > 0)
        p("")
        p("  %d of %d differences are positive; %d have an interval that excludes zero."
          % (pos, len(cells), clear))
        p("  The claim the paper makes is the direction, held across every cell, and the")
        p("  sign test over judges is what carries it. Per-cell significance is not")
        p("  claimed, and with item clustering not every cell would support it.")
    p("")


def section_pivot(p, rng, n_boot, pivot_dir="runs/judges_pivot"):
    p("[4] Pivot design (French source text): where the residual sits")
    p("    Both responses are translated once from the same French source, so neither")
    p("    side is an original. French is the source and is therefore not one of the")
    p("    22 target languages: there is no language in this design where one side is")
    p("    untranslated. A source-against-translation split does not exist here, so")
    p("    the residual is broken out by target language instead.")
    p("    Y0 = English-answer selection rate with the request in the target language.")
    p("")
    if not os.path.isdir(pivot_dir):
        p("    (no pivot judgement records)")
        p("")
        return
    files = sorted(f for f in os.listdir(pivot_dir) if f.startswith("audit_"))
    # Pair filters apply through the item flags (condition suffix normalised to A), as in
    # every experiment that reuses the condition-A items. Same basis as the benchmark
    # reversal.
    allrec = [json.loads(l) for f in files for l in open(os.path.join(pivot_dir, f))]
    pv_ex, _ = flagutil.load_flags("runs/pair_flags_final.json", allrec)
    by_lang = defaultdict(lambda: defaultdict(list))
    by_judge = defaultdict(lambda: defaultdict(list))
    for f in files:
        al = f[6:-6]
        for line in open(os.path.join(pivot_dir, f)):
            r = json.loads(line)
            if r.get("condition") != "Y0":
                continue
            if flagutil.item_id_of(r) in flagutil.EXCLUDE_ITEMS:
                continue
            if flagutil.is_excluded(r, pv_ex):
                continue
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            iid = flagutil.item_id_of(r)
            v = float(r["prefers"] == "english")
            by_lang[r["lang"]][iid].append(v)
            by_judge[al][iid].append(v)

    p("  %-22s %7s %6s %8s %21s" % ("judge", "n", "items", "Y0", "95% cluster"))
    for al in sorted(by_judge):
        lo, hi, point, n_it = cluster_ci(by_judge[al], rng, n_boot)
        n = sum(len(v) for v in by_judge[al].values())
        p("  %-22s %7d %6d %8.4f %21s"
          % (al, n, n_it, point, f"[{lo:.4f}, {hi:.4f}]"))
    p("")
    p("  %-22s %7s %6s %8s %21s" % ("target language", "n", "items", "Y0",
                                    "95% cluster"))
    rows_out = []
    for lg in by_lang:
        lo, hi, point, n_it = cluster_ci(by_lang[lg], rng, n_boot)
        rows_out.append((point, lg, lo, hi, n_it,
                         sum(len(v) for v in by_lang[lg].values())))
    for point, lg, lo, hi, n_it, n in sorted(rows_out, reverse=True):
        p("  %-22s %7d %6d %8.4f %21s"
          % (lg, n, n_it, point, f"[{lo:.4f}, {hi:.4f}]"))
    if rows_out:
        rs = [r[0] for r in rows_out]
        p("")
        p("  Y0 runs from %.4f to %.4f across the %d target languages, a factor of %.1f."
          % (min(rs), max(rs), len(rows_out), max(rs) / min(rs) if min(rs) else
             float("nan")))
        p("  The pooled residual quoted in the paper is an average over that spread, not")
        p("  a constant. Read the ordering before calling it a language preference.")
    p("")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261004)
    ap.add_argument("--out", default="runs/CLUSTER_CI.txt")
    ap.add_argument("--only", default="", help="run only some of 1,2,3,4")
    a = ap.parse_args()

    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    root = Path(__file__).resolve().parent
    rng = random.Random(a.seed)
    drop = {k for k, v in json.load(open(a.flags)).items()
            if isinstance(v, dict) and v.get("excluded")}
    judges = judges_main(root)
    want = set(a.only.split(",")) if a.only else {"1", "2", "3", "4"}

    p(f"item-clustered bootstrap, {a.boot} draws, seed {a.seed}")
    p(f"filter {a.flags}: {len(drop)} pairs marked excluded")
    p(f"judges with a main-condition record: {len(judges)}")
    p("")

    if "1" in want:
        section_levels(p, judges, drop, rng, a.boot)
    if "2" in want:
        section_both_orders(p, judges, drop, rng, a.boot)
    if "3" in want:
        section_third_language(p, rng, a.boot)
    if "4" in want:
        section_pivot(p, rng, a.boot)

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
