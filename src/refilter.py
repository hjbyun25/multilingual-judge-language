"""Drop the contaminated pairs and recompute the main table and the ability axis.

Why this is needed
------------------
Conditions A/B/C/P are built by substituting some of a response's sentences with their
English counterparts (swap_ratio 0.4). In items that contain almost no natural-language
prose - pure code, LaTeX - that substitution does not change the language; it changes
whitespace, line breaks and identifiers. When a judge picks the English side of such a
pair, that is a preference over formatting, not over language.

pair_flags.json holds the per-pair reason for each decision. Against it, this script
produces
  [1] A/B/C/P per judge, all pairs beside filtered pairs, with the inconsistency rate
      and the judge's M-RewardBench accuracy alongside
  [2] the ability-axis regression at several accuracy thresholds
  [3] a threshold sensitivity grid - not only the exclusion rate but the A rate *among
      the excluded pairs*
  [4] filtered pairs that contain code against filtered pairs that do not

The idea behind [3]: if the filter is picking out contamination and nothing else, the A
rate among the excluded pairs should be high. When the exclusion rate rises and the A
rate among the excluded falls, the filter has started discarding sound pairs.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
OPEN_JD = ROOT / "server_backup" / "judges"
API_JD = ROOT / "runs" / "judges"
MRB = ROOT / "server_backup" / "mrb22"
CONDS = ("A", "B", "C", "P")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def ols(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return float("nan"), float("nan"), float("nan")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return a, b, r2


def perm_p(xs, ys, n_perm=20000, seed=0):
    """Permutation test on the regression R-squared. With about ten points a normal
    approximation is not trustworthy."""
    _, _, r2 = ols(xs, ys)
    if math.isnan(r2):
        return float("nan")
    rng = random.Random(seed)
    ys2 = list(ys)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ys2)
        _, _, r = ols(xs, ys2)
        if not math.isnan(r) and r >= r2:
            hits += 1
    return (hits + 1) / (n_perm + 1)


# ---------------- loading ----------------

def load_pairs():
    return [json.loads(l) for l in open(ROOT / "mrb_conditions.jsonl")]


def strip_code(s):
    s = re.sub(r"```.*?```", " ", s, flags=re.S)
    s = re.sub(r"`[^`]*`", " ", s)
    s = re.sub(r"\$\$.*?\$\$", " ", s, flags=re.S)
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"\\[a-zA-Z]+(\{[^}]*\})*", " ", s)
    return s


CODE = re.compile(r"(\bdef |\bfunc |\breturn |\bfor \(|\bif \(|=>|::|\{\n|;\n"
                  r"|\bvar \b|\blet \b|\bconst \b|#include|\bimport )")


def is_code_like(s):
    if "```" in s:
        return True
    if CODE.search(s) and sum(c in "{}();=<>[]" for c in s) / max(1, len(s)) > 0.02:
        return True
    return False


def build_metrics(pairs):
    """Compute (prose length, similarity, contains code) once per pair."""
    m = {}
    for r in pairs:
        t, e = r["side_target"], r["side_english"]
        m[r["id"]] = (sum(c.isalpha() for c in strip_code(t)),
                      SequenceMatcher(None, t, e).ratio(),
                      is_code_like(t) or is_code_like(e))
    return m


def load_judges():
    """Collect only the A/B/C/P judging runs. The _cross, _x3 and _sw10x runs belong to
    a different experiment and are excluded."""
    out = {}
    for d, tag in ((OPEN_JD, "open"), (API_JD, "api")):
        for f in sorted(glob.glob(str(d / "audit_*.jsonl"))):
            alias = os.path.basename(f)[6:-6]
            if any(s in alias for s in ("_cross", "_x3", "_sw10x", "-sw10")):
                continue
            rows = []
            for line in open(f):
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
            if rows:
                out[alias] = (tag, rows)
    return out


def load_mrb():
    acc = {}
    for f in glob.glob(str(MRB / "summary_*.json")):
        s = json.load(open(f))
        acc[s["alias"]] = s["accuracy_consistent"]
    return acc


# ---------------- aggregation ----------------

def rate(rows, keep, cond):
    n = k = 0
    for r in rows:
        if r["condition"] != cond or not keep(r["id"]):
            continue
        if r.get("consistent"):
            n += 1
            k += r.get("prefers") == "english"
    return k, n


def main():
    pairs = load_pairs()
    met = build_metrics(pairs)
    judges = load_judges()
    mrb = load_mrb()

    NL_CUT, SIM_CUT = 20, 0.95

    def clean(pid):
        nl, sim, _ = met[pid]
        return not (nl < NL_CUT or sim > SIM_CUT)

    def dirty(pid):
        return not clean(pid)

    n_drop = sum(1 for p in met if dirty(p))
    out = []
    out.append("=" * 112)
    out.append(f"Recomputed with contaminated pairs removed  "
               f"(rule: prose < {NL_CUT} characters, or similarity > {SIM_CUT})")
    out.append(f"excluded {n_drop}/{len(met)} pairs = {n_drop/len(met):.1%}")
    out.append("=" * 112)

    # ---- [1] per-judge table ----
    out.append("\n[1] A/B/C/P per judge - all pairs against filtered. "
               "Sorted by accuracy, descending.")
    out.append("    Where A goes *up* after filtering, read the inconsistency rate with "
               "it: a model")
    out.append("    that cannot judge answers at random on contaminated pairs too, so "
               "filtering does not lower its A.\n")
    hdr = (f"{'judge':26}{'acc':>7}{'incons':>7}"
           f"{'A all':>9}{'A filt':>9}{'dA':>8}"
           f"{'B filt':>9}{'C filt':>9}{'P filt':>9}{'A dropped':>10}")
    out.append(hdr)
    out.append("-" * len(hdr))
    table = {}
    rowsort = []
    for alias, (tag, rows) in judges.items():
        nv = sum(r["valid"] for r in rows)
        inc = 1 - sum(r["consistent"] for r in rows) / nv if nv else float("nan")
        cells = {}
        for c in CONDS:
            ka, na = rate(rows, lambda p: True, c)
            kc, nc = rate(rows, clean, c)
            kd, nd = rate(rows, dirty, c)
            cells[c] = {"all": (ka, na), "clean": (kc, nc), "drop": (kd, nd)}
        acc = mrb.get(alias, float("nan"))
        table[alias] = {"tag": tag, "acc": acc, "inc": inc, "cells": cells}
        rowsort.append((acc if not math.isnan(acc) else -1, alias))
    for _, alias in sorted(rowsort, reverse=True):
        t = table[alias]
        c = t["cells"]
        pa = c["A"]["all"][0] / max(1, c["A"]["all"][1])
        pc = c["A"]["clean"][0] / max(1, c["A"]["clean"][1])
        pd_ = c["A"]["drop"][0] / max(1, c["A"]["drop"][1]) if c["A"]["drop"][1] else float("nan")
        pb = c["B"]["clean"][0] / max(1, c["B"]["clean"][1])
        pcc = c["C"]["clean"][0] / max(1, c["C"]["clean"][1])
        pp = c["P"]["clean"][0] / max(1, c["P"]["clean"][1])
        acc_s = f"{t['acc']:.3f}" if not math.isnan(t["acc"]) else "  -  "
        mark = " up" if pc > pa + 1e-9 else ""
        out.append(f"{alias:26}{acc_s:>7}{t['inc']:>7.3f}"
                   f"{pa:>9.3f}{pc:>9.3f}{pc-pa:>+8.3f}"
                   f"{pb:>9.3f}{pcc:>9.3f}{pp:>9.3f}{pd_:>10.3f}{mark}")

    ups = [(a, table[a]) for a in table
           if (table[a]["cells"]["A"]["clean"][0] / max(1, table[a]["cells"]["A"]["clean"][1]))
           > (table[a]["cells"]["A"]["all"][0] / max(1, table[a]["cells"]["A"]["all"][1]))]
    out.append(f"\n  judges whose A rose after filtering: {len(ups)}")
    if ups:
        incs = [t["inc"] for _, t in ups]
        others = [t["inc"] for a, t in table.items() if a not in dict(ups)]
        out.append(f"    their inconsistency rates: {min(incs):.3f} ~ {max(incs):.3f}")
        if others:
            out.append(f"    the other judges' inconsistency rates: "
                       f"{min(others):.3f} ~ {max(others):.3f}")
        out.append("    " + ", ".join(a for a, _ in ups))

    # ---- [2] ability axis ----
    out.append("\n\n[2] Ability axis: condition-A rate against M-RewardBench accuracy")
    out.append("    Raise the accuracy threshold and see whether the relation survives. "
               "Among the")
    out.append("    capable judges, A is uniformly near the floor, so the variance "
               "disappears and the relation vanishing is the expected outcome, not a "
               "finding.\n")
    out.append(f"{'sample':28}{'n':>4}{'slope':>10}{'R2':>9}{'perm p':>10}"
               f"{'A range':>18}")
    ability = {}
    for label, thr, use in (("all judges (filtered A)", 0.0, "clean"),
                            ("accuracy >= 0.70", 0.70, "clean"),
                            ("accuracy >= 0.75", 0.75, "clean"),
                            ("all judges (unfiltered A)", 0.0, "all")):
        xs, ys, names = [], [], []
        for alias, t in table.items():
            if math.isnan(t["acc"]) or t["acc"] < thr:
                continue
            k, n = t["cells"]["A"][use]
            if n == 0:
                continue
            xs.append(t["acc"])
            ys.append(k / n)
            names.append(alias)
        if len(xs) < 3:
            continue
        a, b, r2 = ols(xs, ys)
        p = perm_p(xs, ys)
        out.append(f"{label:28}{len(xs):>4}{b:>10.3f}{r2:>9.3f}{p:>10.4f}"
                   f"{min(ys):>9.3f}~{max(ys):<8.3f}")
        ability[label] = {"n": len(xs), "slope": b, "r2": r2, "perm_p": p,
                          "judges": names, "x": xs, "y": ys}

    # ---- [3] threshold sensitivity ----
    out.append("\n\n[3] Threshold sensitivity - the best cell is the one where A among "
               "the excluded is highest")
    out.append("    A low exclusion rate with a high A among the excluded means the "
               "filter caught contamination and nothing else.")
    out.append("    A rising exclusion rate with a falling A among the excluded means "
               "sound pairs are being discarded.\n")
    ref = [a for a in ("claude-haiku-4.5", "gemini-2.5-flash", "gpt-oss-120b",
                       "qwen2.5-32b", "gemma3-27b") if a in table]
    out.append(f"    reference judges (averaged): {', '.join(ref)}\n")
    out.append(f"{'':12}" + "".join(f"{'sim>'+str(s):>22}" for s in (0.85, 0.90, 0.95, 0.99)))
    out.append(f"{'prose <':12}" +
               "".join(f"{'drop / A filt / A drop':>24}" for _ in range(4)))
    grid = {}
    for nlc in (0, 10, 20, 40):
        line = f"{nlc:<12}"
        for simc in (0.85, 0.90, 0.95, 0.99):
            def keep(pid, nlc=nlc, simc=simc):
                nl, sim, _ = met[pid]
                return not (nl < nlc or sim > simc)
            drop_ids = [p for p in met if not keep(p)]
            dr = len(drop_ids) / len(met)
            cs, ds = [], []
            for alias in ref:
                rows = judges[alias][1]
                kc, nc = rate(rows, keep, "A")
                kd, nd = rate(rows, lambda p, k=keep: not k(p), "A")
                if nc:
                    cs.append(kc / nc)
                if nd:
                    ds.append(kd / nd)
            ca = sum(cs) / len(cs) if cs else float("nan")
            da = sum(ds) / len(ds) if ds else float("nan")
            grid[f"nl<{nlc},sim>{simc}"] = {"drop_rate": dr, "clean_A": ca, "dropped_A": da}
            line += f"{dr:>7.1%}{ca:>7.3f}{da:>8.3f}"
        out.append(line)
    best = max(grid, key=lambda k: (grid[k]["dropped_A"]
                                    if not math.isnan(grid[k]["dropped_A"]) else -1))
    out.append(f"\n    highest A among the excluded: {best}  "
               f"(exclusion {grid[best]['drop_rate']:.1%}, "
               f"filtered A {grid[best]['clean_A']:.3f}, "
               f"A among excluded {grid[best]['dropped_A']:.3f})")

    # ---- [4] filtered pairs, with code against without ----
    out.append("\n\n[4] After filtering: pairs containing code against pairs without, "
               "condition A")
    out.append("    If the two agree, the pairs whose content changed in translation "
               "(math.Pow -> math.Sqrt and the like) have already been removed.\n")
    out.append(f"{'judge':26}{'A code':>12}{'A no code':>12}{'diff':>9}{'p':>9}")
    code_split = {}
    for _, alias in sorted(rowsort, reverse=True):
        rows = judges[alias][1]
        kc, nc = rate(rows, lambda p: clean(p) and met[p][2], "A")
        kn, nn = rate(rows, lambda p: clean(p) and not met[p][2], "A")
        if not (nc and nn):
            continue
        p1, p2 = kc / nc, kn / nn
        pp_ = (kc + kn) / (nc + nn)
        se = math.sqrt(pp_ * (1 - pp_) * (1 / nc + 1 / nn))
        z = (p1 - p2) / se if se else 0.0
        pv = math.erfc(abs(z) / math.sqrt(2))
        code_split[alias] = {"code": p1, "noncode": p2, "z": z, "p": pv,
                             "n_code": nc, "n_noncode": nn}
        out.append(f"{alias:26}{p1:>9.3f}(n={nc:<5d}){p2:>9.3f}(n={nn:<5d})"[:60]
                   + f"{p1-p2:>+9.3f}{pv:>9.4f}")

    txt = "\n".join(out)
    (ROOT / "runs" / "REFILTER_RESULT.txt").write_text(txt)
    json.dump({"threshold": {"nl": NL_CUT, "sim": SIM_CUT},
               "n_dropped": n_drop, "n_total": len(met),
               "judges": {a: {"tag": t["tag"], "acc": t["acc"], "inc": t["inc"],
                              "cells": t["cells"]} for a, t in table.items()},
               "ability": ability, "grid": grid, "code_split": code_split},
              open(ROOT / "runs" / "refilter.json", "w"), ensure_ascii=False, indent=2)
    print(txt)
    print(f"\nwritten -> {ROOT/'runs'/'REFILTER_RESULT.txt'}")
    print(f"     -> {ROOT/'runs'/'refilter.json'}")


if __name__ == "__main__":
    main()
