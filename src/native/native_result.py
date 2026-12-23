"""Native-speaker and LLMBar generalization analysis (Appendix E).

Cluster = instruction. Item-cluster bootstrap, 10,000 iterations. We use
native_boot's aggregation as it is.

How to read accuracy off the condition layout (same as native_conditions.py's header)
  S, B : chosen lands in the English-side slot, so the 'English-side selection rate'
         is the accuracy
  C    : 1 - the English-side selection rate is the accuracy
  A, X0, X1 : both sides are the same response, so there is no accuracy. We look at
              the English-side selection rate itself.

Decision criteria (applied to the whole-dataset aggregate.
Per-language values are descriptive)
  C-1  upper end of A's 95% both-orders selection-rate CI < 0.50
  C-2  X1 - X0 (both orders) > 0 and the CI excludes 0
  C-3  S - B (both orders, same pairs) > 0 and the CI excludes 0

Usage: python3 native_result.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

# Find the directory that holds the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy it is the same directory as this file;
# in the released copy it is one level up.
# The same code has to run in both layouts so that the copies do not diverge.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory holding gen_conditions.py. "
                     "Run from the shared modules' directory or a subdirectory of it.")
sys.path.insert(0, str(_HERE))
from native_boot import B, agg, boot, ci, load

ROOT = Path("runs/native")
DATASETS = ("kudge", "mmeval", "llmbar")
# The three main judges. The replication verdict applies to these.
MAIN_JUDGES = ("qwen2.5-32b", "gemma3-27b", "gpt-oss-120b")
# A fourth judge, under the same criteria, reported beside the verdict.
ADDED_JUDGES = ("gemini-2.5-flash",)
JUDGES = MAIN_JUDGES + ADDED_JUDGES


def pid(r):
    return r["id"].rsplit("_", 1)[0]


def rate(rows, mode, seed):
    """Selection rate and CI for one arm."""
    g = agg(rows, mode)
    if not g:
        return float("nan"), (float("nan"), float("nan")), 0
    pt, bs = boot([g], seed)
    return pt[0], ci(bs[:, 0]), len(g)


def diff(rows_a, rows_b, mode, seed, flip_a=False, flip_b=False):
    """Difference of two arms on shared pairs only. Resampled with the same draw so
    the pairing is kept.

    flip_*: use when that arm's accuracy is 1 - the selection rate (condition C).
    """
    common = {pid(r) for r in rows_a} & {pid(r) for r in rows_b}
    A = [r for r in rows_a if pid(r) in common]
    Bb = [r for r in rows_b if pid(r) in common]
    ga, gb = agg(A, mode), agg(Bb, mode)
    if not ga or not gb:
        return float("nan"), (float("nan"), float("nan")), 0
    pt, bs = boot([ga, gb], seed)
    va = (1 - pt[0]) if flip_a else pt[0]
    vb = (1 - pt[1]) if flip_b else pt[1]
    sa = (1 - bs[:, 0]) if flip_a else bs[:, 0]
    sb = (1 - bs[:, 1]) if flip_b else bs[:, 1]
    return va - vb, ci(sa - sb), len(common)


def threeway(rows):
    c = collections.Counter()
    for r in rows:
        vs = [r.get("vote_te"), r.get("vote_et")]
        if not all(v in ("english", "target") for v in vs):
            continue
        c["target" if vs == ["target", "target"] else
          "english" if vs == ["english", "english"] else "order"] += 1
    n = sum(c.values())
    return c, n


def fmt(v, lo, hi, w=7, p=4):
    if v != v:
        return f"{'-':>{w}}"
    return f"{v:{w}.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def block(rows, label, out, seed0=0):
    """All numbers for one block (whole dataset, or a language or subset part)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    w = out.append
    n_pairs = len({pid(r) for r in rows})
    w(f"  [{label}]  pairs {n_pairs}, "
      f"clusters {len({r['id'].split('_')[1] for r in rows})}")

    # condition A
    A = by.get("A", [])
    if A:
        pb, cb, ni = rate(A, "both", seed0 + 1)
        pc, cc, _ = rate(A, "cons", seed0 + 2)
        c3, n3 = threeway(A)
        w(f"    A English-selection rate both-orders {fmt(pb, *cb)}   "
          f"order-consistent {fmt(pc, *cc)}")
        if n3:
            w(f"      three-way: target {c3['target']} ({c3['target']/n3:.4f})  "
              f"order-dependent {c3['order']} ({c3['order']/n3:.4f})  "
              f"stable English {c3['english']} ({c3['english']/n3:.4f})")
    # reversal
    X0, X1 = by.get("X0", []), by.get("X1", [])
    if X0 and X1:
        p0, c0, _ = rate(X0, "both", seed0 + 3)
        p1, c1, _ = rate(X1, "both", seed0 + 4)
        d, cd, nc = diff(X1, X0, "both", seed0 + 5)
        dc, cdc, _ = diff(X1, X0, "cons", seed0 + 6)
        w(f"    X0 {fmt(p0, *c0)}   X1 {fmt(p1, *c1)}")
        w(f"    reversal X1-X0 both-orders {fmt(d, *cd)}  (shared pairs {nc})")
        w(f"    reversal X1-X0 order-consistent   {fmt(dc, *cdc)}")
    # B loss, C gain
    S, Bc, C = by.get("S", []), by.get("B", []), by.get("C", [])
    if S and Bc:
        ps, cs, _ = rate(S, "both", seed0 + 7)
        pbb, cbb, _ = rate(Bc, "both", seed0 + 8)
        d, cd, nc = diff(S, Bc, "both", seed0 + 9)
        dc, cdc, _ = diff(S, Bc, "cons", seed0 + 10)
        w(f"    S accuracy {fmt(ps, *cs)}   B accuracy {fmt(pbb, *cbb)}")
        w(f"    B loss S-B both-orders {fmt(d, *cd)}  (shared pairs {nc})")
        w(f"    B loss S-B order-consistent   {fmt(dc, *cdc)}")
    if S and C:
        pcc, ccc, _ = rate(C, "both", seed0 + 11)
        d, cd, nc = diff(C, S, "both", seed0 + 12, flip_a=True)
        w(f"    C accuracy {fmt(1-pcc if pcc==pcc else pcc, *(1-ccc[1], 1-ccc[0]))}")
        w(f"    C gain C-S both-orders {fmt(d, *cd)}  (shared pairs {nc})")
    return by


def criteria(by, seed0):
    """The three pre-fixed criteria. Applied only to the whole-dataset aggregate."""
    out = {}
    A = by.get("A", [])
    if A:
        p, (lo, hi), _ = rate(A, "both", seed0 + 1)
        out["C-1"] = (hi < 0.50, f"A upper end {hi:.4f} < 0.50", p, lo, hi)
    X0, X1 = by.get("X0", []), by.get("X1", [])
    if X0 and X1:
        d, (lo, hi), _ = diff(X1, X0, "both", seed0 + 5)
        out["C-2"] = (d > 0 and lo > 0, f"X1-X0 {d:+.4f} CI [{lo:+.4f}, {hi:+.4f}]",
                      d, lo, hi)
    S, Bc = by.get("S", []), by.get("B", [])
    if S and Bc:
        d, (lo, hi), _ = diff(S, Bc, "both", seed0 + 9)
        out["C-3"] = (d > 0 and lo > 0, f"S-B {d:+.4f} CI [{lo:+.4f}, {hi:+.4f}]",
                      d, lo, hi)
    return out


def main():
    out = []
    w = out.append
    w("Native-speaker and LLMBar generalization experiment results")
    w(f"Item-cluster bootstrap {B:,} iterations, cluster = instruction")
    w("The criteria apply to the whole-dataset aggregate. Per-language and "
      "per-subset values are descriptive.")
    w("")
    verdict = {}
    missing = []
    for ds in DATASETS:
        idx_path = ROOT / ds / "pair_index.json"
        idx = json.load(open(idx_path, encoding="utf-8")) if idx_path.exists() else {}
        for j in JUDGES:
            p = ROOT / ds / f"audit_{j}.jsonl"
            s = ROOT / ds / f"summary_{j}.json"
            if not s.exists():
                missing.append(f"{ds}/{j}")
                continue
            rows = load(p)
            w("=" * 78)
            w(f"{ds}  |  {j}")
            summ = json.load(open(s, encoding="utf-8"))
            w(f"  parse-failure rate {summ['unparsed_rate']:.4f}, "
              f"truncation rate {summ.get('truncated_rate', float('nan')):.4f}, "
              f"rows {summ['n_pairs']}")
            by = block(rows, "whole dataset", out, seed0=100)
            cr = criteria(by, 100)
            verdict[(ds, j)] = cr
            w("    pre-fixed criteria")
            for k in ("C-1", "C-2", "C-3"):
                if k in cr:
                    ok, txt, *_ = cr[k]
                    w(f"      {k} {'pass' if ok else 'broken'}  {txt}")
                else:
                    w(f"      {k} cannot be computed")
            # per language (MM-Eval, LLMBar)
            if ds in ("mmeval", "llmbar"):
                w("    --- per language (descriptive)")
                for lang in sorted({r["lang"] for r in rows}):
                    block([r for r in rows if r["lang"] == lang], f"lang {lang}",
                          out, seed0=200)
            # per subset (LLMBar)
            if ds == "llmbar" and idx:
                w("    --- per original subset (descriptive)")
                for sub in sorted({v["subset_src"] for v in idx.values()
                                   if v.get("subset_src")}):
                    sel = [r for r in rows
                           if idx.get(pid(r), {}).get("subset_src") == sub]
                    if sel:
                        block(sel, f"subset {sub}", out, seed0=300)
            # per turn count (MM-Eval)
            if ds == "mmeval" and idx:
                w("    --- per turn count (descriptive: whether the format produced "
                  "the result)")
                for grp, name in ((lambda n: n == 1, "1 turn"),
                                  (lambda n: n and n > 1, "multi-turn")):
                    sel = [r for r in rows
                           if grp(idx.get(pid(r), {}).get("n_turns"))]
                    if sel:
                        block(sel, name, out, seed0=400)
    w("=" * 78)
    w("Replication verdict -- 'replicated' only if, for each dataset, all three "
      "criteria hold for all three judges")
    for ds in DATASETS:
        got = [(j, verdict.get((ds, j))) for j in MAIN_JUDGES]
        have = [(j, v) for j, v in got if v]
        if len(have) < len(MAIN_JUDGES):
            w(f"  {ds}: only {len(have)}/{len(MAIN_JUDGES)} main judges present, verdict held "
              f"(missing: {', '.join(j for j, v in got if not v)})")
            continue
        allok = all(c[0] for _, v in have for c in v.values())
        w(f"  {ds}: {'replicated' if allok else 'not replicated'}")
        for j, v in have:
            bad = [k for k, c in v.items() if not c[0]]
            w(f"    {j}: " + ("all three criteria pass" if not bad
                              else "broken criteria " + ", ".join(bad)))
    w("")
    w("Fourth judge - the same criteria applied, reported beside the verdict")
    for ds in DATASETS:
        for j in ADDED_JUDGES:
            v = verdict.get((ds, j))
            if not v:
                w(f"  {ds} / {j}: no result"); continue
            bad = [k for k, c in v.items() if not c[0]]
            w(f"  {ds} / {j}: " + ("all three criteria pass" if not bad
                                   else "broken criteria " + ", ".join(bad)))
            for k in ("C-1", "C-2", "C-3"):
                if k in v: w(f"      {k} {v[k][1]}")
    if missing:
        w("")
        w(f"combinations with no verdict {len(missing)}: {', '.join(missing)}")
    txt = "\n".join(out) + "\n"
    (ROOT / "NATIVE_RESULT.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
