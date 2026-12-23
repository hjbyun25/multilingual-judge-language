"""Analysis of the judge-model (M-Prometheus) experiment, Appendix E.

Three criteria, the same as for the replication on further benchmarks (Appendix E):
  G1  the both-orders condition-A rate stays below 50% (upper bound of the interval)
  G2  reversal X1 - X0 > 0, interval excluding zero
  G3  loss on B (S - B) > 0, interval excluding zero
  G1 to G3 are judged on the both-orders footing.
Competence check: accuracy on S of at least 0.75 on the order-consistent footing, the
  footing on which the main experiment's 0.75 selection threshold was set
  (accuracy_consistent of the competence run). Mixing footings lets one model pass and
  fail at once (the 7B model does, 0.813 against 0.733), so one footing is fixed here.

Contamination-filter lookup keys, the easiest place to go wrong
  flagutil.flag_key normalises the condition suffix to A. That is right only for the
  sub-experiments that reuse the condition-A response pairs (reversal X0/X1, the 2x2,
  balancing). Conditions B, C and P of the main experiment have different pairs and
  their own flags (exclusion A 11.5%, B 16.6%, C 15.0%, P 24.9%), so the abcp arm is
  looked up by its own condition key, the raw id. This matches runs/judges_filtered.
    cross arm -> flagutil.is_excluded (normalised to A), as in x3_final.py
    abcp arm  -> r["id"] in EX (own key)
    S arm     -> own key. The flag file may carry no S keys, so the match rate is printed
                 and a zero rate is reported as "no filter applied to this arm".
  The match rate is printed for every path.

Accuracy on B and C is compared with S on the same (language, item), as cost_both.py does
for Section 4.4, so the S arm needs no filter of its own. The competence check uses all S.

Footings: order-consistent and both-orders, never mixed.
Intervals: item-clustered bootstrap, 10,000 resamples, seed 20261011. X0 and X1 share draws.

Usage: python src/rm/rm_analyze.py   (reads runs/rm/<alias>_{cross,S,abcp}.jsonl and runs/pair_flags_final.json)
"""
import json, collections, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import flagutil

NB = 10000
SEED = 20261011
D = "runs/rm"
MODELS = ["mprom7b", "mprom14b", "sky8b"]
FLAGS = "runs/pair_flags_final.json"
FL = json.load(open(FLAGS))
EX = {k for k, v in FL.items() if isinstance(v, dict) and v.get("excluded")}
print(f"flags marked excluded: {len(EX)}")

def load(m, arm):
    p = f"{D}/{m}_{arm}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def filt(rows, arm):
    """Apply the contamination filter with the key that fits the arm and print the match rate."""
    rows = [r for r in rows if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS]
    if not rows: return rows
    if arm == "cross":
        hit = sum(1 for r in rows if flagutil.flag_key(r) in FL)
        kept = [r for r in rows if not flagutil.is_excluded(r, EX)]
        key = "normalised to A"
    else:
        hit = sum(1 for r in rows if r["id"] in FL)
        kept = [r for r in rows if r["id"] not in EX]
        key = "own condition"
    print(f"    filter ({key} key) match rate {hit/len(rows):.4f}  {len(rows)} -> {len(kept)} pairs")
    if hit / len(rows) < 0.5:
        print(f"    [note] low match rate: the filter barely applies to this arm")
    return kept

def tab(rows, mode, want_english=True):
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        it = flagutil.item_id_of(r)
        if mode == "cons":
            if not (r.get("consistent") and r.get("prefers") is not None): continue
            v = 1.0 if r["prefers"] == "english" else 0.0
        else:
            vs = [r.get("vote_te"), r.get("vote_et")]
            if not all(x in ("english", "target") for x in vs): continue
            v = vs.count("english") / 2
        g[it][0] += v if want_english else 1 - v
        g[it][1] += 1
    return g

def boot(gs, seed=SEED):
    its = sorted(set().union(*[set(g) for g in gs])) if gs else []
    if not its: return None
    N = [np.array([g.get(i, [0, 0])[0] for i in its], float) for g in gs]
    Dn = [np.array([g.get(i, [0, 0])[1] for i in its], float) for g in gs]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(its), [1/len(its)]*len(its), size=NB)
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = np.array([n.sum()/d.sum() if d.sum() else np.nan for n, d in zip(N, Dn)])
        bs = np.stack([(w @ n)/(w @ d) for n, d in zip(N, Dn)], 1)
    ok = np.isfinite(bs).all(1)
    if not ok.all():
        print(f"    [warn] {int((~ok).sum())}/{NB} draws had a zero denominator and were dropped")
    return pt, bs[ok], len(its)

def ci(x): return np.percentile(x, 2.5), np.percentile(x, 97.5)

summary = {}
for m in MODELS:
    arms = {a: load(m, a) for a in ("cross", "S", "abcp")}
    if not any(arms.values()):
        print(f"\n{m}: no records, skipped"); continue
    print("\n" + "=" * 80)
    print(f"{m}")
    print("=" * 80)
    for a, rs in arms.items():
        print(f"  {a:6s} {len(rs)} pairs")
    kept = {}
    for a, rs in arms.items():
        if rs: kept[a] = filt(rs, a)

    # parse failure rate
    print("  [parse] failure rate by arm")
    for a, rs in kept.items():
        n = sum(1 for r in rs for v in (r.get("vote_te"), r.get("vote_et")))
        bad = sum(1 for r in rs for v in (r.get("vote_te"), r.get("vote_et"))
                  if v not in ("english", "target"))
        if n: print(f"    {a:6s} {bad}/{n} = {bad/n:.4f}")

    res = {}
    for mode, mname in (("cons", "order-consistent"), ("both", "both-orders")):
        print(f"\n  [{mname} footing]")
        # condition A
        if "abcp" in kept:
            A = [r for r in kept["abcp"] if r.get("condition") == "A"]
            b = boot([tab(A, mode)])
            if b:
                pt, bs, nit = b; lo, hi = ci(bs[:, 0])
                res[(mode, "A")] = (pt[0], lo, hi)
                print(f"    condition A English rate {pt[0]*100:6.2f}% [{lo*100:.2f}, {hi*100:.2f}]  items {nit}")
        # reversal
        if "cross" in kept:
            X0 = [r for r in kept["cross"] if r.get("condition") == "X0"]
            X1 = [r for r in kept["cross"] if r.get("condition") == "X1"]
            b = boot([tab(X0, mode), tab(X1, mode)])
            if b:
                pt, bs, nit = b
                d = bs[:, 1] - bs[:, 0]; lo, hi = ci(d)
                res[(mode, "rev")] = (pt[1]-pt[0], lo, hi)
                print(f"    X0 {pt[0]*100:6.2f}%  X1 {pt[1]*100:6.2f}%  "
                      f"X1-X0 {(pt[1]-pt[0])*100:+6.2f} [{lo*100:+.2f}, {hi*100:+.2f}] points  items {nit}")
                f = collections.Counter()
                d0 = {flagutil.item_of(r): r for r in X0 if r.get("consistent") and r.get("prefers")}
                d1 = {flagutil.item_of(r): r for r in X1 if r.get("consistent") and r.get("prefers")}
                for k in set(d0) & set(d1):
                    if d0[k]["prefers"] != d1[k]["prefers"]:
                        f["en" if d1[k]["prefers"] == "english" else "op"] += 1
                if mode == "cons":
                    print(f"    changed judgments {sum(f.values())}, toward English {f['en']}")
        # Accuracy on B and C and the loss on B, matched to S on the same (language, item),
        # as cost_both.py does: S is not filtered on its own, only the S of the (language,
        # item) pairs where B (or C) survived enters, and the difference is taken on the same
        # pairs. The competence check (0.75) alone uses all of S.
        if "abcp" in kept and "S" in kept:
            Sby = {flagutil.item_of(r): r for r in kept["S"]}
            def readable(r):
                return r is not None and all(
                    r.get(k) in ("english", "target") for k in ("vote_te", "vote_et"))
            def val(r, want_english):
                if mode == "cons":
                    if not (r.get("consistent") and r.get("prefers") is not None): return None
                    v = 1.0 if r["prefers"] == "english" else 0.0
                else:
                    vs = [r.get("vote_te"), r.get("vote_et")]
                    if not all(x in ("english", "target") for x in vs): return None
                    v = vs.count("english") / 2
                return v if want_english else 1 - v
            for cond, want in (("B", True), ("C", False)):
                gX = collections.defaultdict(lambda: [0.0, 0])
                gS = collections.defaultdict(lambda: [0.0, 0])
                n_pair = 0
                for r in kept["abcp"]:
                    if r.get("condition") != cond: continue
                    srec = Sby.get(flagutil.item_of(r))
                    if not readable(r) or not readable(srec): continue
                    vx = val(r, want); vs_ = val(srec, True)
                    if vx is None or vs_ is None: continue
                    it = flagutil.item_id_of(r)
                    gX[it][0] += vx; gX[it][1] += 1
                    gS[it][0] += vs_; gS[it][1] += 1
                    n_pair += 1
                b = boot([gX, gS])
                if not b: continue
                pt, bs, nit = b
                if cond == "B":
                    d = bs[:, 1] - bs[:, 0]; lo, hi = ci(d)
                    res[(mode, "loss")] = (pt[1]-pt[0], lo, hi)
                    print(f"    B {pt[0]:.3f}  S(matched) {pt[1]:.3f}  "
                          f"loss on B (S-B) {pt[1]-pt[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                          f"matched pairs {n_pair}, items {nit}")
                else:
                    d = bs[:, 0] - bs[:, 1]; lo, hi = ci(d)
                    print(f"    C {pt[0]:.3f}  S(matched) {pt[1]:.3f}  "
                          f"gain on C (C-S) {pt[0]-pt[1]:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                          f"matched pairs {n_pair}, items {nit}")
            # competence check on all of S
            bS = boot([tab(kept["S"], mode, True)])
            if bS:
                res[(mode, "S")] = bS[0][0]
                lo, hi = ci(bS[1][:, 0])
                print(f"    accuracy on S (all, competence check) {bS[0][0]:.3f} [{lo:.3f}, {hi:.3f}]  "
                      f"items {bS[2]}")
    summary[m] = res

print("\n" + "=" * 80)
print("Replication criteria G1 to G3 (both-orders footing)")
print("=" * 80)
for m, res in summary.items():
    print(f"\n  {m}")
    a = res.get(("both", "A"))
    if a: print(f"    G1 condition A upper bound below 50%: {a[2]*100:.2f}%  "
                f"{'holds' if a[2] < 0.5 else 'fails'}")
    r = res.get(("both", "rev"))
    if r: print(f"    G2 X1-X0 > 0, excludes 0: {r[0]*100:+.2f} [{r[1]*100:+.2f}, {r[2]*100:+.2f}]  "
                f"{'holds' if r[0] > 0 and r[1] > 0 else 'fails'}")
    l = res.get(("both", "loss"))
    if l: print(f"    G3 loss on B > 0, excludes 0: {l[0]:+.3f} [{l[1]:+.3f}, {l[2]:+.3f}]  "
                f"{'holds' if l[0] > 0 and l[1] > 0 else 'fails'}")
    s = res.get(("cons", "S"))     # competence check on the order-consistent footing
    if s is not None:
        print(f"    competence check, accuracy on S (order-consistent) {s:.3f}  "
              f"{'0.75 or above, passes' if s >= 0.75 else 'below 0.75, read for direction only'}")
        sb = res.get(("both", "S"))
        if sb is not None:
            print(f"      (both-orders footing {sb:.3f}, not used for the check)")
print("\ndone")
