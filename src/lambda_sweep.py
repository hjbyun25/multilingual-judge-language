"""Partial-correction lambda sweep - how much of the language penalty to undo.

No GPU needed. It reads only the judgement files (audit_*.jsonl).

Background
----------
Full correction (lambda=1) lowered accuracy. Condition B rises, but condition C
collapses. In C the language penalty was holding the judge to the correct
decision.

So what happens if only part of it is undone.

    corrected logit = observed logit - lambda*beta0*l - beta_len*dlen        (lambda >= 0)

lambda=0 is no correction, lambda=1 is full correction. We sweep lambda for the optimum.

Three design corrections are built in
-------------------------------------
1. **The baseline is computed through the same pipeline.** The cell probability ->
   logit -> undo -> probability path itself shaves off noise and changes the
   accuracy. So the baseline is lambda=0 passed along the identical path. Compared
   against the observed accuracy, smoothing masquerades as correction.
2. **Conditions are treated as dummies.** beta0 is estimated from condition A alone.
   Put the condition in as a linear variable and fit everything together and the
   intercept is dragged towards B and C.
3. **A->0.5 is measured as a mean predicted probability.** Measuring it as the
   share of cells above a threshold mixes in the skew of the length distribution.

And the optimism bias in choosing lambda itself is blocked
-----------------------------------------------------
Choosing lambda* on one set of data and measuring the gain on the same data
overstates it. We split the items in half, choose lambda* on one half and measure the
gain on the other. The number for the paper is this held-out value.

Usage
-----
    python lambda_sweep.py --audits "runs/judges/audit_*.jsonl" \
        --out runs/lambda_sweep.json
    python lambda_sweep.py --audits "..." --lam-max 2.0 --lam-step 0.05
"""

from __future__ import annotations

import argparse
import glob
import json, os
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

EPS = 0.5                                   # Haldane-Anscombe
CORRECT_IS_ENGLISH = {"B": True, "C": False}


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def alias_of(path: str) -> str:
    m = re.search(r"audit_(.+)\.jsonl$", Path(path).name)
    return m.group(1) if m else Path(path).stem


def load(paths: list[str], quiet: bool = False) -> list[dict]:
    rows = []
    for p in paths:
        alias, n_all, n_keep = alias_of(p), 0, 0
        import flagutil
        for r in flagutil.maybe_drop((json.loads(l) for l in open(p)),
                                     label=f"lambda_sweep/{os.path.basename(p)}"):
            n_all += 1
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            if r.get("condition") not in ("A", "B", "C", "P"):
                continue
            a, b = r.get("len_english"), r.get("len_target")
            rows.append({
                "judge": alias,
                "item": r.get("id", f"{n_all}"),
                "lang": r.get("lang"),
                "subset": r.get("subset", "unknown"),
                "cond": r["condition"],
                "eng": 1 if r["prefers"] == "english" else 0,
                "dlen": math.log(max(a, 1) / max(b, 1)) if (a and b) else None,
            })
            n_keep += 1
        if not quiet:
            print(f"[load] {alias:24s} consistent {n_keep}/{n_all}")
    return rows


def item_key(r: dict) -> str:
    """Item identifier. When id has the form 'ko_17_B', the condition suffix is
    stripped so that records group by item."""
    s = str(r["item"])
    return re.sub(r"_[ABCP]$", "", s)


# --------------------------------------------------------------------------- #
# basic formulas
# --------------------------------------------------------------------------- #

def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def inv_logit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rate(rows: list[dict]) -> float:
    n = len(rows)
    if n == 0:
        return float("nan")
    return (sum(r["eng"] for r in rows) + EPS) / (n + 2 * EPS)


def mean_dlen(rows: list[dict]) -> float:
    v = [r["dlen"] for r in rows if r["dlen"] is not None]
    return float(np.mean(v)) if v else 0.0


def fit_beta_len(rows: list[dict]) -> float:
    """Length-gap coefficient in condition A. Zero when length info is missing."""
    dat = [(r["dlen"], r["eng"]) for r in rows if r["dlen"] is not None]
    if len(dat) < 50:
        return 0.0
    x = np.array([d for d, _ in dat], float)
    y = np.array([e for _, e in dat], float)
    sd = x.std()
    if sd < 1e-9:
        return 0.0
    x = (x - x.mean()) / sd
    b0, b1 = logit(float(y.mean())), 0.0
    for _ in range(50):
        eta = b0 + b1 * x
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-6, None)
        X = np.column_stack([np.ones_like(x), x])
        z = eta + (y - p) / w
        try:
            beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (z * w))
        except np.linalg.LinAlgError:
            break
        if abs(beta[1] - b1) < 1e-9:
            b0, b1 = beta
            break
        b0, b1 = beta
    return float(b1)


def estimate_beta0(rows_A: list[dict], beta_len: float,
                   min_n: int = 40) -> dict[str, float]:
    """Language penalty beta0 - estimated from condition A only, per task (subset).

    This is the same as treating the condition as a dummy: the A intercept is read
    from the A data alone.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows_A:
        groups[r["subset"]].append(r)
    allv = logit(rate(rows_A)) - beta_len * mean_dlen(rows_A)
    out = {"__all__": allv}
    for k, g in groups.items():
        out[k] = (logit(rate(g)) - beta_len * mean_dlen(g)
                  if len(g) >= min_n else allv)
    return out


# --------------------------------------------------------------------------- #
# applying lambda
# --------------------------------------------------------------------------- #

def cells_of(rows: list[dict], conds: tuple[str, ...]) -> dict[tuple, list[dict]]:
    c: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["cond"] in conds:
            c[(r["cond"], r["subset"], r["lang"])].append(r)
    return c


def acc_at(cells: dict[tuple, list[dict]], beta0: dict[str, float],
           beta_len: float, lam: float) -> dict[str, float]:
    """Expected accuracy at lambda. lambda=0 is the baseline passed along the same pipeline.

    Per-condition accuracy and overall accuracy are computed together.
    """
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [n, ok]
    for (cond, subset, lang), g in cells.items():
        n = len(g)
        b0 = beta0.get(subset, beta0["__all__"])
        eta = logit(rate(g)) - lam * b0 - beta_len * mean_dlen(g)
        p_eng = inv_logit(eta)
        p_ok = p_eng if CORRECT_IS_ENGLISH[cond] else 1 - p_eng
        for key in (cond, "ALL"):
            agg[key][0] += n
            agg[key][1] += p_ok * n
    return {k: (v[1] / v[0] if v[0] else float("nan")) for k, v in agg.items()}


def a_rate_at(cells_A: dict[tuple, list[dict]], beta0: dict[str, float],
              beta_len: float, lam: float) -> float:
    """Mean predicted probability in condition A. If the correction is the right
    size this should be close to 0.5."""
    tot = acc = 0.0
    for (_, subset, _), g in cells_A.items():
        n = len(g)
        b0 = beta0.get(subset, beta0["__all__"])
        p = inv_logit(logit(rate(g)) - lam * b0 - beta_len * mean_dlen(g))
        tot += n
        acc += p * n
    return acc / tot if tot else float("nan")


def sweep(rows: list[dict], lams: np.ndarray) -> dict:
    """lambda sweep for one judge. Estimation uses all of condition A."""
    A = [r for r in rows if r["cond"] == "A"]
    BC = [r for r in rows if r["cond"] in CORRECT_IS_ENGLISH]
    if len(A) < 100 or len(BC) < 100:
        return {}
    bl = fit_beta_len(A)
    b0 = estimate_beta0(A, bl)
    cBC = cells_of(BC, ("B", "C"))
    cA = cells_of(A, ("A",))

    curve = []
    for lam in lams:
        a = acc_at(cBC, b0, bl, float(lam))
        curve.append({
            "lam": float(lam),
            "acc_B": a.get("B", float("nan")),
            "acc_C": a.get("C", float("nan")),
            "acc_all": a["ALL"],
            "a_rate": a_rate_at(cA, b0, bl, float(lam)),
        })
    base = curve[0]["acc_all"]                 # lambda=0, same pipeline
    for c in curve:
        c["gain"] = c["acc_all"] - base
        c["sizing_err"] = abs(c["a_rate"] - 0.5)
    best = max(curve, key=lambda c: c["acc_all"])
    best_size = min(curve, key=lambda c: c["sizing_err"])
    return {
        "beta_len": bl, "beta0": b0, "has_len": any(r["dlen"] is not None for r in A),
        "n_A": len(A), "n_BC": len(BC),
        "acc_base": base, "curve": curve,
        "lam_best_acc": best["lam"], "gain_best": best["gain"],
        "sizing_at_best": best["sizing_err"],
        "lam_best_sizing": best_size["lam"], "sizing_min": best_size["sizing_err"],
    }


# --------------------------------------------------------------------------- #
# held-out lambda selection
# --------------------------------------------------------------------------- #

def split_items(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Half and half by item, so that A/B/C of one item are not split apart."""
    keys = sorted({item_key(r) for r in rows})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    half = set(keys[i] for i in perm[: len(keys) // 2])
    a = [r for r in rows if item_key(r) in half]
    b = [r for r in rows if item_key(r) not in half]
    return a, b


def heldout_gain(rows: list[dict], lams: np.ndarray,
                 reps: int = 20, seed: int = 0) -> dict:
    """Choose lambda* on one half and measure the gain on the other, alternating sides."""
    gains, lams_sel, sizes = [], [], []
    for rep in range(reps):
        p1, p2 = split_items(rows, seed + rep)
        for est, ev in ((p1, p2), (p2, p1)):
            A_e = [r for r in est if r["cond"] == "A"]
            A_v = [r for r in ev if r["cond"] == "A"]
            BC_e = [r for r in est if r["cond"] in CORRECT_IS_ENGLISH]
            BC_v = [r for r in ev if r["cond"] in CORRECT_IS_ENGLISH]
            if min(len(A_e), len(A_v), len(BC_e), len(BC_v)) < 60:
                continue
            bl = fit_beta_len(A_e)
            b0 = estimate_beta0(A_e, bl)
            cBC_e, cBC_v = cells_of(BC_e, ("B", "C")), cells_of(BC_v, ("B", "C"))
            cA_v = cells_of(A_v, ("A",))
            # lambda* comes from the estimation half
            lam_star = max(
                lams, key=lambda L: acc_at(cBC_e, b0, bl, float(L))["ALL"])
            # the gain from the evaluation half, its own lambda=0 as the baseline
            base = acc_at(cBC_v, b0, bl, 0.0)["ALL"]
            got = acc_at(cBC_v, b0, bl, float(lam_star))["ALL"]
            gains.append(got - base)
            lams_sel.append(float(lam_star))
            sizes.append(abs(a_rate_at(cA_v, b0, bl, float(lam_star)) - 0.5))
    if not gains:
        return {}
    g = np.asarray(gains)
    return {
        "n_folds": len(gains),
        "gain_mean": float(g.mean()),
        "gain_ci": [float(np.quantile(g, 0.025)), float(np.quantile(g, 0.975))],
        "lam_star_mean": float(np.mean(lams_sel)),
        "lam_star_sd": float(np.std(lams_sel)),
        "sizing_at_lam_star": float(np.mean(sizes)),
        "frac_positive": float((g > 0).mean()),
    }


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #

def show_curve(alias: str, res: dict, every: int = 4) -> None:
    print(f"\n[{alias}]  A={res['n_A']}  B+C={res['n_BC']}  "
          f"beta_len={res['beta_len']:+.3f}"
          f"{'' if res['has_len'] else '  (no length info)'}")
    b0 = {k: v for k, v in res["beta0"].items() if k != "__all__"}
    print("  beta0 per task: " + (", ".join(f"{k}={v:+.2f}" for k, v in sorted(b0.items()))
                          or f"single {res['beta0']['__all__']:+.2f}"))
    print(f"  {'lam':>5} {'acc_B':>7} {'acc_C':>7} {'acc_BC':>7} "
          f"{'d(vs lam0)':>12} {'A->0.5 err':>11}")
    for i, c in enumerate(res["curve"]):
        if i % every and c["lam"] not in (0.0, res["lam_best_acc"]):
            continue
        mark = "  <= best" if c["lam"] == res["lam_best_acc"] else ""
        print(f"  {c['lam']:5.2f} {c['acc_B']:7.3f} {c['acc_C']:7.3f} "
              f"{c['acc_all']:7.3f} {c['gain']:+12.4f} {c['sizing_err']:11.3f}{mark}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audits", required=True)
    ap.add_argument("--out", default="runs/lambda_sweep.json")
    ap.add_argument("--lam-max", type=float, default=1.5)
    ap.add_argument("--lam-step", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-every", type=int, default=4)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.audits))
    if not paths:
        raise SystemExit(f"no judgement file found: {args.audits}")
    rows = load(paths)
    if not rows:
        raise SystemExit("there are no consistent pairs.")

    lams = np.arange(0.0, args.lam_max + 1e-9, args.lam_step)
    by_judge: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_judge[r["judge"]].append(r)

    results = {}
    print("\n===== lambda sweep =====")
    for alias in sorted(by_judge):
        res = sweep(by_judge[alias], lams)
        if not res:
            print(f"\n[{alias}] too few samples - skipped")
            continue
        show_curve(alias, res, args.show_every)
        ho = heldout_gain(by_judge[alias], lams, args.reps, args.seed)
        res["heldout"] = ho
        if ho:
            print(f"  held-out: lambda* = {ho['lam_star_mean']:.2f} "
                  f"+/- {ho['lam_star_sd']:.2f}  ->  gain {ho['gain_mean']:+.4f} "
                  f"[{ho['gain_ci'][0]:+.4f}, {ho['gain_ci'][1]:+.4f}]  "
                  f"(positive {ho['frac_positive']*100:.0f}% of {ho['n_folds']} fold)")
        results[alias] = res

    if not results:
        raise SystemExit("no judge was computed.")

    # ---- summary ---- #
    print("\n===== summary (on the held-out basis) =====")
    print(f"{'judge':24} {'lam*':>6} {'gain':>9} {'95% CI':>19} "
          f"{'size err lam*':>14} {'lam1 gain':>9}")
    hg, hl = [], []
    for a, r in sorted(results.items(),
                       key=lambda x: -(x[1].get("heldout", {}).get("gain_mean", -9))):
        ho = r.get("heldout")
        one = next((c for c in r["curve"] if abs(c["lam"] - 1.0) < 1e-9), None)
        g1 = one["gain"] if one else float("nan")
        if not ho:
            print(f"{a:24} {'-':>6}")
            continue
        print(f"{a:24} {ho['lam_star_mean']:6.2f} {ho['gain_mean']:+9.4f} "
              f"[{ho['gain_ci'][0]:+.4f},{ho['gain_ci'][1]:+.4f}]{'':>2} "
              f"{ho['sizing_at_lam_star']:14.3f} {g1:+9.4f}")
        hg.append(ho["gain_mean"])
        hl.append(ho["lam_star_mean"])

    g = np.asarray(hg)
    L = np.asarray(hl)
    S = np.asarray([results[a]["heldout"]["sizing_at_lam_star"]
                    for a in results if results[a].get("heldout")])
    pos = int((g > 0).sum())
    print(f"\nheld-out mean gain {g.mean():+.4f}  (positive {pos}/{len(g)} judge)")
    print(f"mean selected lambda* {L.mean():.2f} (sd {L.std():.2f})")
    print(f"mean size error at lambda* {S.mean():.3f}  "
          f"(this far off 0.5 - it must be 0.1 or less to be called a correction)")

    GAIN_MIN = 0.01          # must beat the free gain that curvature alone gives
    SIZE_MAX = 0.10          # upper bound for calling the correction size right

    print("\nverdict")
    ok_gain = g.mean() > GAIN_MIN and pos >= 0.7 * len(g)
    ok_size = S.mean() < SIZE_MAX
    if ok_gain and ok_size:
        print("  Partial correction holds. The gain exceeds the curvature effect, and")
        print("  the correction size at lambda* is sound (A near 0.5). There is a case for")
        print("  conditional (confidence-based) correction -> proceed with paper Sec. 5.5")
    elif ok_gain and not ok_size:
        print("  Accuracy rises but the correction size is wrong. At lambda* condition A is")
        print(f"  {S.mean():.3f} away from 0.5. That is not a correction but a small")
        print("  push towards English that harvests the curvature gain - the accuracy")
        print("  metric has an interior optimum by construction (B near 0.5 gains")
        print("  fast, C near 0 loses slowly). It cannot serve as an improvement.")
        print("  -> Confirm a negative result; report the curvature as methodology.")
    elif abs(g.mean()) <= GAIN_MIN or L.mean() < 0.1:
        print("  The gain does not clear the curvature. The language penalty is not")
        print("  something to undo. -> A negative result; the remaining time goes to")
        print("  the question-language cross experiment and tooling (new bias axis)")
    else:
        print("  The gain is negative. Undoing it loses -> positive evidence for the")
        print("  claim that 'the preference for language match is a legitimate quality")
        print("  criterion'. The data backs the decision to say preference, not bias")

    print("\nHow to read this")
    print("  - The gain is the difference from lambda=0 passed along the same pipeline.")
    print("    Against observed accuracy, cell smoothing masquerades as correction.")
    print("  - lambda* is chosen on one half of the items and the gain measured on the")
    print("    other. Choosing on the same data creates an optimism bias.")
    print("  - 'size err at lambda*' is how far condition A's mean predicted probability")
    print("    sits from 0.5. Accuracy alone cannot say whether the correction size")
    print("    is right. Logistic curvature puts the accuracy-optimal lambda below 1")
    print("    almost always, and an interior optimum appears even for a pure-noise")
    print("    penalty. The size error is minimal at lambda=1 by design, so report both.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
