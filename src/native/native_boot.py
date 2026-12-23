"""Shared aggregation for the native-speaker experiment -- item-cluster
bootstrap. Cluster = instruction.

We use the conventions of cluster_boot_all.py exactly as they are.
  'cons' is the selection rate that uses only the pairs which came out
  order-consistent in both orders (the paper's default).
  'both' averages the two orders and counts a split pair as 0.5.
Cluster ids are read with flagutil.item_id_of -- the cluster is the first
token of the id that is digits only.
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

# Find the directory that holds the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy it is the same directory as this
# file; in the public copy it is one level up. The same code has to run in both
# arrangements, otherwise the copies drift apart.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory containing "
                     "gen_conditions.py. Run this from the same directory as "
                     "the shared modules, or from below it.")
sys.path.insert(0, str(_HERE))
import flagutil

B = 10000


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def item(r):
    return flagutil.item_id_of(r)


def agg(rows, mode):
    """cluster -> [sum of English-side selections, denominator]"""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        vs = [r.get("vote_te"), r.get("vote_et")]
        if mode == "cons":
            if r.get("consistent") and r.get("prefers") is not None:
                g[item(r)][0] += r["prefers"] == "english"
                g[item(r)][1] += 1
        elif all(v in ("english", "target") for v in vs):
            g[item(r)][0] += sum(v == "english" for v in vs) / 2
            g[item(r)][1] += 1
    return g


def boot(gs, seed):
    """Resample several arms at the same time from the same draw. The same
    clusters get paired with one another."""
    rng = np.random.default_rng(seed)
    its = sorted(set().union(*[set(g) for g in gs])) if gs else []
    if not its:
        return np.array([]), np.zeros((B, 0))
    N = [np.array([g.get(i, [0, 0])[0] for i in its], float) for g in gs]
    D = [np.array([g.get(i, [0, 0])[1] for i in its], float) for g in gs]
    w = rng.multinomial(len(its), [1 / len(its)] * len(its), size=B)
    # An item with no usable pair in one arm has denominator 0 there. A draw made only of
    # such items has no rate. Those draws are dropped and **the number dropped is
    # reported** -- never passed on silently as NaN. Same as cluster_boot_all.py.
    # None of the 810,000 draws in this experiment hit it, but other data will.
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = np.array([n.sum() / d.sum() if d.sum() > 0 else np.nan
                       for n, d in zip(N, D)])
        bs = np.stack([(w @ n) / (w @ d) for n, d in zip(N, D)], 1)
    ok = np.isfinite(bs).all(1)
    if not ok.all():
        print(f"  [warn] {int((~ok).sum())} of {B} draws had a zero denominator, dropped")
    return pt, bs[ok]


def ci(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def pairs_of(rows, cond):
    return {r["id"].rsplit("_", 1)[0] for r in rows if r["condition"] == cond}
