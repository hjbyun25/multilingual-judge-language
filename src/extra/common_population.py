"""Table 2 (four arms of the reversal) on a common analysis population (Appendix G.2).

Table 2 uses order-consistent rates in each arm, so changing the prompt or the substitution
ratio also changes which pairs contribute. This script recomputes the contrast on all matched
pairs and on common subsets.

Footings (all four arms of a judge are computed on the same footing)
  F1  single-arm order-consistent   = the paper's Table 2 (sanity check, must reproduce it)
  F2  both orders, all valid pairs   each arm keeps every pair with two parsable votes,
                                      an order-dependent pair counts 0.5 (no selection on outcome)
  F3  both orders, common valid set  only (language, item) keys valid in all four arms
  F4  order-consistent, common set   only keys order-consistent in all four arms
Quantities (log-odds, natural log)
  shift40   = L(40%, e) - L(40%, t)        shiftF = L(full, e) - L(full, t)
  mix_t     = L(40%, t) - L(full, t)       mix_e  = L(40%, e) - L(full, e)
  ratio     = max(|mix_t|, |mix_e|) / shiftF   (paper: below 0.5 in all five judges)
Log-odds use the plain logit of the rate and fall back to Haldane (k+.5)/(n+1) only when a rate
is exactly 0 or 1. Intervals: 10,000 item-clustered bootstrap draws, the four arms resampled
together, seed 20261125.

Run from the release root, next to runs/ and src/:
    python3 src/extra/common_population.py > runs/COMMON_POPULATION.txt
"""
import json, math, os, sys, collections
import numpy as np

ROOT_SRC = os.environ.get("LANGJUDGE_SRC", "src")
sys.path.insert(0, ROOT_SRC)
import flagutil                                    # noqa: E402
import importlib.util                               # noqa: E402
spec = importlib.util.spec_from_file_location("x3", os.path.join(ROOT_SRC, "x3_final.py"))
x3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(x3)

B = int(os.environ.get("N_BOOT", 10000))
FL = json.load(open(x3.FLAGS_PATH))
EX = {k for k, v in FL.items() if isinstance(v, dict) and v.get("excluded")}
ARMS = [("t40", "X0", "X0"), ("e40", "X1", "X1"), ("tF", "X0@1", "X0"), ("eF", "X1@1", "X1")]


def keep(r):
    return flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS and not flagutil.is_excluded(r, EX)


def load_arm(judge, src_arm, cond):
    path = x3.SRC[src_arm][judge]
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("condition") != cond or not keep(r):
            continue
        key = (r.get("lang"), flagutil.item_id_of(r))
        votes = (r.get("vote_te"), r.get("vote_et"))
        valid = all(v in ("english", "target") for v in votes)
        cons = bool(r.get("consistent")) and r.get("prefers") in ("english", "target")
        out[key] = dict(valid=valid,
                        both=(sum(v == "english" for v in votes) / 2) if valid else None,
                        cons=cons,
                        cval=(1.0 if r.get("prefers") == "english" else 0.0) if cons else None)
    return out


def logit(k, n):
    if n <= 0:
        return float("nan")
    p = k / n
    if p <= 0 or p >= 1:
        p = (k + .5) / (n + 1)
    return math.log(p / (1 - p))


def quantities(K, N):
    L = {a: logit(K[a], N[a]) for a in K}
    s40, sF = L["e40"] - L["t40"], L["eF"] - L["tF"]
    mt, me = L["t40"] - L["tF"], L["e40"] - L["eF"]
    return dict(rate={a: (K[a] / N[a] if N[a] else float("nan")) for a in K}, n=dict(N),
                shift40=s40, shiftF=sF, mix_t=mt, mix_e=me,
                ratio=max(abs(mt), abs(me)) / sF if sF else float("nan"))


def footing_rows(arms, footing):
    """Return {arm: {key: value}} restricted to the footing's population."""
    if footing == "F1":
        return {a: {k: d["cval"] for k, d in arms[a].items() if d["cons"]} for a in arms}
    if footing == "F2":
        return {a: {k: d["both"] for k, d in arms[a].items() if d["valid"]} for a in arms}
    if footing == "F3":
        common = set.intersection(*[{k for k, d in arms[a].items() if d["valid"]} for a in arms])
        return {a: {k: arms[a][k]["both"] for k in common} for a in arms}
    if footing == "F4":
        common = set.intersection(*[{k for k, d in arms[a].items() if d["cons"]} for a in arms])
        return {a: {k: arms[a][k]["cval"] for k in common} for a in arms}
    raise ValueError(footing)


def boot(rows):
    items = sorted({k[1] for a in rows for k in rows[a]})
    idx = {it: i for i, it in enumerate(items)}
    num = {a: np.zeros(len(items)) for a in rows}
    den = {a: np.zeros(len(items)) for a in rows}
    for a in rows:
        for k, v in rows[a].items():
            num[a][idx[k[1]]] += v
            den[a][idx[k[1]]] += 1
    K = {a: num[a].sum() for a in rows}
    N = {a: den[a].sum() for a in rows}
    pt = quantities(K, N)
    rng = np.random.default_rng(20261125)
    w = rng.multinomial(len(items), [1 / len(items)] * len(items), size=B)
    draws = collections.defaultdict(list)
    for b in range(B):
        Kb = {a: float(w[b] @ num[a]) for a in rows}
        Nb = {a: float(w[b] @ den[a]) for a in rows}
        if min(Nb.values()) <= 0:
            continue
        q = quantities(Kb, Nb)
        for f in ("shift40", "shiftF", "mix_t", "mix_e", "ratio"):
            draws[f].append(q[f])
        draws["shiftF_minus_2maxmix"].append(q["shiftF"] - 2 * max(abs(q["mix_t"]), abs(q["mix_e"])))
    ci = {f: tuple(np.percentile(v, [2.5, 97.5])) for f, v in draws.items()}
    return pt, ci, len(items)


def main():
    print(__doc__.split("\n\n")[0])
    print(f"judges: {', '.join(x3.JUDGES)}   bootstrap draws {B}\n")
    summary = collections.defaultdict(list)
    for footing in ("F1", "F2", "F3", "F4"):
        print(f"===== {footing} =====")
        print(f"{'judge':18s}{'t40':>7}{'e40':>7}{'tF':>7}{'eF':>7}   {'n(t40/e40/tF/eF)':>24}"
              f"{'shift40':>9}{'shiftF':>9}{'mix_t':>8}{'mix_e':>8}{'ratio':>7}   95% CI ratio      shiftF-2max|mix|")
        for j in x3.JUDGES:
            arms = {a: load_arm(j, src, cond) for a, src, cond in ARMS}
            rows = footing_rows(arms, footing)
            pt, ci, nit = boot(rows)
            r = pt["rate"]; n = pt["n"]
            lo, hi = ci["ratio"]; dlo, dhi = ci["shiftF_minus_2maxmix"]
            print(f"{j:18s}{r['t40']*100:7.2f}{r['e40']*100:7.1f}{r['tF']*100:7.2f}{r['eF']*100:7.1f}   "
                  f"{int(n['t40']):>5}/{int(n['e40']):>5}/{int(n['tF']):>5}/{int(n['eF']):>5}"
                  f"{pt['shift40']:9.2f}{pt['shiftF']:9.2f}{pt['mix_t']:8.2f}{pt['mix_e']:8.2f}{pt['ratio']:7.2f}"
                  f"   [{lo:.2f}, {hi:.2f}]      [{dlo:+.2f}, {dhi:+.2f}]")
            summary[footing].append((j, pt, ci))
        print()
    print("===== reading =====")
    for footing, rs in summary.items():
        below = sum(pt["ratio"] < 0.5 for _, pt, _ in rs)
        ci_below = sum(ci["ratio"][1] < 0.5 for _, _, ci in rs)
        cross = sum(abs(pt["mix_t"]) > abs(pt["mix_e"]) for _, pt, _ in rs)
        sF = [pt["shiftF"] for _, pt, _ in rs]; s4 = [pt["shift40"] for _, pt, _ in rs]
        mx = [max(abs(pt["mix_t"]), abs(pt["mix_e"])) for _, pt, _ in rs]
        print(f"{footing}: max|mixing| below half the full-pair shift in {below}/{len(rs)} judges "
              f"(upper CI below 0.5 in {ci_below}/{len(rs)}); |mix_t| > |mix_e| (bounds cross) in {cross}/{len(rs)}; "
              f"shift40 {min(s4):.2f}-{max(s4):.2f}, shiftF {min(sF):.2f}-{max(sF):.2f}, max|mixing| {min(mx):.2f}-{max(mx):.2f}")


if __name__ == "__main__":
    main()
