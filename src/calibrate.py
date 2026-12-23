"""Language-penalty post-hoc calibration.

No GPU needed. Uses only the judgement records already written
(runs/judges/audit_*.jsonl).

Idea
----
In condition A the two responses have the same content and differ only in language, so
the log-odds of picking the English side observed in A is exactly the **penalty carried
by language alone**, beta0.

    logit P(picks English side | A, judge j, task t) = beta0(j,t) + beta_len(j) * dlen

We undo that quantity in the actual judgements.

    calibrated logit = observed logit - beta0(j,t) * ell - beta_len(j) * dlen
    ell = +1 (English side on the right) / -1 (on the left) / 0 (same language)

In our data the "English side" is always fixed on one side, so ell = +1.

What performance is measured with
--------------------------------
B and C carry a human-assigned correct answer.
    B: English side = chosen   -> picking the English side is correct
    C: English side = rejected -> picking the target-language side is correct
So we can measure "judging accuracy on pairs that differ in language", and compare it
before and after calibration.

The language penalty obstructs the correct answer in B and helps it in C. If the net
effect is positive, calibration is an improvement; if it is negative, the result is "the
penalty actually helps". Either way it is worth reporting.

Group-level calibration
-----------------------
Judgements are stored as a single letter, A or B, so there is no per-item logit. We
therefore bin the items into (judge, condition, task, language, length band) cells,
calibrate at the cell level by turning the cell probability into a logit, and turn it
back into a probability to recount the correct answers. For the question "does
calibration raise accuracy" this level is enough.

Per-item exact calibration would need the "A"/"B" token log-probabilities stored on a
judge re-run (--need-logits prints the instructions).

Usage
-----
    python calibrate.py --audits "runs/judges/audit_*.jsonl" \
        --out runs/calibration.json

    python calibrate.py --audits "runs/judges/audit_qwen2.5-32b.jsonl" \
        --per-judge          # one judge in detail
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

EPS = 0.5  # Haldane-Anscombe correction


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def alias_of(path: str) -> str:
    m = re.search(r"audit_(.+)\.jsonl$", Path(path).name)
    return m.group(1) if m else Path(path).stem


def load(paths: list[str]) -> list[dict]:
    """Read the judgement records and keep only the consistent pairs.

    Fields each row needs: lang, subset, condition, consistent, prefers
    prefers is "english" or "target".
    Where length information (len_target / len_english) is present, the length term is
    applied as well.
    """
    _load_lens()
    rows = []
    for p in paths:
        alias = alias_of(p)
        n_all = n_keep = 0
        import flagutil
        for r in flagutil.maybe_drop(
                (json.loads(l) for l in open(p)), label=f"calibrate/{alias}"):
            n_all += 1
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            cond = r.get("condition")
            if cond not in ("A", "B", "C", "P"):
                continue
            rows.append({
                "judge": alias,
                "lang": r.get("lang"),
                "subset": r.get("subset", "unknown"),
                "cond": cond,
                "eng": 1 if r["prefers"] == "english" else 0,
                "dlen": _dlen({**r, "id": r.get("id")}),
            })
            n_keep += 1
        print(f"[load] {alias:24s} consistent {n_keep}/{n_all}")
    return rows


# The judgement files hold no lengths. We pull them out of the condition file by id to
# keep the length term alive. (This term being absent was the part of the calibration
# experiment that was never run.)
_LEN: dict[str, tuple[int, int]] = {}


def _load_lens(path: str = "mrb_conditions.jsonl") -> None:
    import os
    if _LEN or not os.path.exists(path):
        return
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        t, e = r.get("side_target"), r.get("side_english")
        if r.get("id") and t and e:
            _LEN[r["id"]] = (len(t), len(e))
    print(f"[len] {len(_LEN)} pair lengths from condition file - length term applied")


def _dlen(r: dict) -> float | None:
    """log(English side length / target-language side length). None when absent."""
    a, b = r.get("len_english"), r.get("len_target")
    if (not a or not b) and r.get("id") in _LEN:
        b, a = _LEN[r["id"]]
    if not a or not b:
        return None
    return math.log(max(a, 1) / max(b, 1))


# --------------------------------------------------------------------------- #
# estimation
# --------------------------------------------------------------------------- #

def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def inv_logit(x: float) -> float:
    # With the length term in, x passes +/-700 on pairs with a large dlen and overflows.
    if x > 500:
        return 1.0
    if x < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def rate(rows: list[dict]) -> tuple[float, int, int]:
    """(English-selection rate, successes, total). Haldane-corrected proportion."""
    n = len(rows)
    k = sum(r["eng"] for r in rows)
    if n == 0:
        return float("nan"), 0, 0
    return (k + EPS) / (n + 2 * EPS), k, n


def fit_beta_len(rows: list[dict]) -> float:
    """Estimate the length-gap coefficient in condition A with a 1-D logistic.

    Returns 0 when there is no length information (the length term drops out of the
    calibration). A few Newton steps are enough.
    """
    dat = [(r["dlen"], r["eng"]) for r in rows if r["dlen"] is not None]
    if len(dat) < 50:
        return 0.0
    x = np.array([d for d, _ in dat], dtype=float)
    y = np.array([e for _, e in dat], dtype=float)
    x = (x - x.mean()) / (x.std() + 1e-9)          # standardise
    b0, b1 = logit(y.mean()), 0.0
    for _ in range(50):
        eta = b0 + b1 * x
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-6, None)
        X = np.column_stack([np.ones_like(x), x])
        z = eta + (y - p) / w
        W = np.diag(w)
        try:
            beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ z)
        except np.linalg.LinAlgError:
            break
        if abs(beta[1] - b1) < 1e-8:
            b0, b1 = beta
            break
        b0, b1 = beta
    return float(b1)


def estimate_beta0(
    rows_A: list[dict],
    by_task: bool,
    beta_len: float,
    min_n: int = 40,
) -> dict[str, float]:
    """Estimate the language penalty beta0 in condition A.

    by_task=True  -> beta0 per task type (key: subset)
    by_task=False -> a single constant (key: "__all__")

    Where the length term is present, beta0 is the intercept left after its contribution
    has been subtracted.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows_A:
        groups[r["subset"] if by_task else "__all__"].append(r)

    overall, _, _ = rate(rows_A)
    fallback = logit(overall) - beta_len * _mean_dlen(rows_A)

    out = {}
    for key, g in groups.items():
        if len(g) < min_n:
            out[key] = fallback          # too few samples, use the overall value
            continue
        p, _, _ = rate(g)
        out[key] = logit(p) - beta_len * _mean_dlen(g)
    out.setdefault("__all__", fallback)
    return out


def _mean_dlen(rows: list[dict]) -> float:
    v = [r["dlen"] for r in rows if r["dlen"] is not None]
    return float(np.mean(v)) if v else 0.0


# --------------------------------------------------------------------------- #
# calibration and accuracy
# --------------------------------------------------------------------------- #

# Is "picking the English side" the correct answer in each condition
CORRECT_IS_ENGLISH = {"B": True, "C": False}


def accuracy(rows: list[dict]) -> tuple[float, int]:
    """Accuracy before calibration. English is correct in B, target language in C."""
    n = ok = 0
    for r in rows:
        if r["cond"] not in CORRECT_IS_ENGLISH:
            continue
        n += 1
        want = CORRECT_IS_ENGLISH[r["cond"]]
        ok += int(bool(r["eng"]) == want)
    return (ok / n if n else float("nan")), n


def calibrated_accuracy(
    rows: list[dict],
    beta0: dict[str, float],
    beta_len: float,
) -> tuple[float, int, dict]:
    """Calibrate cell by cell, then compute the expected accuracy.

    A cell is (condition, task, language). The cell's observed selection rate is turned
    into a logit, and beta0 and the length term are subtracted to give the calibrated
    probability. That probability is used to recount the expected number of correct
    answers ('expected' accuracy, because it rests on cell probabilities rather than
    per-item judgements).
    """
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["cond"] in CORRECT_IS_ENGLISH:
            cells[(r["cond"], r["subset"], r["lang"])].append(r)

    tot = exp_ok = 0.0
    detail = {}
    for (cond, subset, lang), g in cells.items():
        p_obs, _, n = rate(g)
        b0 = beta0.get(subset, beta0["__all__"])
        adj = logit(p_obs) - b0 - beta_len * _mean_dlen(g)
        p_cal = inv_logit(adj)
        want_eng = CORRECT_IS_ENGLISH[cond]
        p_correct = p_cal if want_eng else (1 - p_cal)
        tot += n
        exp_ok += p_correct * n
        detail.setdefault(cond, {"n": 0, "obs": 0.0, "cal": 0.0})
        d = detail[cond]
        d["n"] += n
        d["obs"] += (p_obs if want_eng else 1 - p_obs) * n
        d["cal"] += p_correct * n
    for c, d in detail.items():
        d["acc_obs"] = d["obs"] / d["n"] if d["n"] else float("nan")
        d["acc_cal"] = d["cal"] / d["n"] if d["n"] else float("nan")
    return (exp_ok / tot if tot else float("nan")), int(tot), detail


def calibrated_A_rate(
    rows_A: list[dict],
    beta0: dict[str, float],
    beta_len: float,
) -> float:
    """The English-selection rate in condition A once calibration is applied.

    If the calibration is the right size this should come out near 0.5. Well above 0.5
    is over-calibration - the accuracy metric rewards over-calibration, so this value
    must always be read alongside it.
    """
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows_A:
        cells[(r["subset"], r["lang"])].append(r)
    tot = acc = 0.0
    for (subset, lang), g in cells.items():
        p_obs, _, n = rate(g)
        b0 = beta0.get(subset, beta0["__all__"])
        p_cal = inv_logit(logit(p_obs) - b0 - beta_len * _mean_dlen(g))
        tot += n
        acc += p_cal * n
    return acc / tot if tot else float("nan")


def split_half(rows_A: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Split condition A in half (estimation half / unused half)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows_A))
    half = len(rows_A) // 2
    return [rows_A[i] for i in idx[:half]], [rows_A[i] for i in idx[half:]]


def bootstrap_gain(
    rows_est: list[dict],
    rows_eval: list[dict],
    by_task: bool,
    iters: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for the accuracy change brought by calibration."""
    rng = np.random.default_rng(seed)
    gains = []
    ne, nv = len(rows_est), len(rows_eval)
    for _ in range(iters):
        e = [rows_est[i] for i in rng.integers(0, ne, ne)]
        v = [rows_eval[i] for i in rng.integers(0, nv, nv)]
        bl = fit_beta_len(e)
        b0 = estimate_beta0(e, by_task, bl)
        a_obs, _ = accuracy(v)
        a_cal, _, _ = calibrated_accuracy(v, b0, bl)
        if not (math.isnan(a_obs) or math.isnan(a_cal)):
            gains.append(a_cal - a_obs)
    if not gains:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(gains)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #

def run_one(alias: str, rows: list[dict], args) -> dict:
    A = [r for r in rows if r["cond"] == "A"]
    BC = [r for r in rows if r["cond"] in ("B", "C")]
    same_lang = [r for r in rows if r["cond"] == "P"]
    if len(A) < 100 or len(BC) < 100:
        print(f"  [{alias}] too few samples (A={len(A)}, B+C={len(BC)}) - skipped")
        return {}

    beta_len = fit_beta_len(A)
    has_len = any(r["dlen"] is not None for r in A)

    # 1) estimate on all of A and apply to B/C
    b0_task = estimate_beta0(A, True, beta_len)
    b0_const = estimate_beta0(A, False, beta_len)
    a_obs, n_bc = accuracy(BC)
    a_task, _, det_task = calibrated_accuracy(BC, b0_task, beta_len)
    a_const, _, _ = calibrated_accuracy(BC, b0_const, beta_len)

    # 2) estimate on one half and apply to the rest (overfitting check)
    est, _ = split_half(A, args.seed)
    bl_h = fit_beta_len(est)
    b0_h = estimate_beta0(est, True, bl_h)
    a_half, _, _ = calibrated_accuracy(BC, b0_h, bl_h)

    # 3) on same-language pairs (P) the calibration must be 0 (implementation check)
    p_rate, _, p_n = rate(same_lang) if same_lang else (float("nan"), 0, 0)

    # 4) is the calibration the right size - does condition A go to 0.5
    a_rate_task = calibrated_A_rate(A, b0_task, beta_len)
    a_rate_const = calibrated_A_rate(A, b0_const, beta_len)

    # 5) CI for the change
    g_mean, g_lo, g_hi = bootstrap_gain(A, BC, True, args.iters, args.seed)

    res = {
        "judge": alias,
        "n_A": len(A), "n_BC": n_bc, "n_P": p_n,
        "beta_len": beta_len, "has_length_info": has_len,
        "beta0_by_task": b0_task, "beta0_const": b0_const["__all__"],
        "q_star_note": "q* = -beta0/beta_q is for reading; calibration uses beta0",
        "acc_observed": a_obs,
        "acc_calibrated_task": a_task,
        "acc_calibrated_const": a_const,
        "acc_calibrated_splithalf": a_half,
        "gain_task": a_task - a_obs,
        "gain_const": a_const - a_obs,
        "gain_splithalf": a_half - a_obs,
        "gain_ci": [g_lo, g_hi], "gain_boot_mean": g_mean,
        "per_condition": det_task,
        "P_rate_unchanged": p_rate,
        "A_rate_after_task": a_rate_task,
        "A_rate_after_const": a_rate_const,
        "sizing_error_task": abs(a_rate_task - 0.5),
        "sizing_error_const": abs(a_rate_const - 0.5),
    }

    print(f"\n  [{alias}]  A={len(A)}  B+C={n_bc}  beta_len={beta_len:+.3f}"
          f"{'' if has_len else '  (no length info -> length term not applied)'}")
    print(f"    beta0 (per task): " + (", ".join(
        f"{k}={v:+.2f}" for k, v in sorted(b0_task.items()) if k != "__all__") or "-"))
    print(f"    beta0 (single)  : {b0_const['__all__']:+.3f}")
    for c in ("B", "C"):
        d = det_task.get(c)
        if d:
            print(f"    {c}: accuracy {d['acc_obs']:.3f} -> {d['acc_cal']:.3f} "
                  f"({d['acc_cal']-d['acc_obs']:+.3f}, n={d['n']})")
    print(f"    overall accuracy {a_obs:.3f} -> {a_task:.3f} "
          f"({a_task-a_obs:+.3f})   95% CI [{g_lo:+.3f}, {g_hi:+.3f}]")
    print(f"    single-constant calibration {a_const:.3f} ({a_const-a_obs:+.3f})  "
          f"| half-sample estimate {a_half:.3f} ({a_half-a_obs:+.3f})")
    print(f"    calibration size check - does condition A go to 0.5: "
          f"per task {a_rate_task:.3f} (error {abs(a_rate_task-0.5):.3f}) "
          f"| single {a_rate_const:.3f} (error {abs(a_rate_const-0.5):.3f})")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audits", required=True, help="glob pattern")
    ap.add_argument("--out", default="runs/calibration.json")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-judge", action="store_true",
                    help="to look at one judge in detail")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.audits))
    if not paths:
        raise SystemExit(f"no judgement file found: {args.audits}")
    rows = load(paths)
    if not rows:
        raise SystemExit("No consistent pairs. Check the audit output format.")

    by_judge: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_judge[r["judge"]].append(r)

    print("\n===== calibration result per judge =====")
    results = {}
    for alias in sorted(by_judge):
        res = run_one(alias, by_judge[alias], args)
        if res:
            results[alias] = res

    # ---- summary ---- #
    if results:
        print("\n===== summary =====")
        print(f"{'judge':24} {'acc pre':>9} {'acc post':>9} {'change':>7} "
              f"{'95% CI':>17} {'A->0.5 err':>11}")
        gains, sizing = [], []
        for a, r in sorted(results.items(), key=lambda x: -x[1]["gain_task"]):
            print(f"{a:24} {r['acc_observed']:9.3f} "
                  f"{r['acc_calibrated_task']:9.3f} {r['gain_task']:+7.3f} "
                  f"[{r['gain_ci'][0]:+.3f},{r['gain_ci'][1]:+.3f}]{'':>2} "
                  f"{r['sizing_error_task']:11.3f}")
            gains.append(r["gain_task"])
            sizing.append(r["sizing_error_task"])
        g = np.asarray(gains)
        sz = np.asarray(sizing)
        pos = int((g > 0).sum())
        print(f"\nmean change {g.mean():+.4f}  (improved in {pos}/{len(g)} judges)")
        print(f"mean calibration size error {sz.mean():.4f}  "
              f"(how far condition A lands from 0.5)")
        print("\nverdict")
        if g.mean() > 0 and pos >= 0.7 * len(g):
            print("  calibration raises accuracy -> the remedy holds. On to Sec. 5.5")
        elif abs(g.mean()) < 0.005:
            print("  no real change -> the language penalty barely affects accuracy.")
            print("  the honest move is to report the diagnosis and drop the remedy")
        else:
            print("  calibration lowers accuracy -> evidence for 'preferring the same")
            print("  language is a legitimate quality criterion'. This too is worth")
            print("  reporting, and it backs the decision not to call it bias")

        print("\nwarning - why accuracy alone must not be read on its own")
        print("  The accuracy metric rewards over-calibration. B has low accuracy, so")
        print("  there is room to raise it, while C is already high with little room")
        print("  to lower. So pushing hard toward English alone already yields a large")
        print("  net gain. That is why 'does condition A go to 0.5' must be read")
        print("  alongside. Even with accuracy up, A far past 0.5 is over-correction.")
        print("\nwarning - other points")
        print("  - 'expected' accuracy from cell probabilities. Per-item calibration")
        print("    needs 'A'/'B' token logprobs stored on a judge re-run, 1 token each")
        if not any(r["has_length_info"] for r in results.values()):
            print("  - no len_target/len_english in the judgement files, so the length")
            print("    term is not applied. Add token counts in gen_conditions output.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
