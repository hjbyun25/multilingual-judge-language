"""Analysis of the prompt-language balancing route (Appendix J.4).

Prints four predictions P1 to P4 and the reading rule applied to them.

Eight arms = four conditions x two prompt languages
  A_t A_e  condition A      metric: rate of selecting the English side (bias grows with distance from 0.5)
  B_t B_e  condition B      metric: accuracy, correct if the English side is chosen
  C_t C_e  condition C      metric: accuracy, correct if the target-language side is chosen
  S_t S_e  same-language    metric: accuracy. The stored label "english" marks the chosen side
           (as described in runs/instrlang/GATE.md)

The two footings are never mixed.
  cons  each arm uses only its own order-consistent pairs, so denominators differ by arm.
  both  all valid pairs, an order-dependent pair counts 0.5.

The balanced score is defined on the both-orders footing only. It is the mean
of a pair's four votes (two prompt languages x two orders).

Intervals: item-clustered bootstrap, 10,000 resamples, seed 20261010. All quantities are
computed on the same draw, so intervals of differences are paired.

Usage: python src/balance/balance_analyze.py [runs/balance]
"""
import json, sys, collections, os
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flagutil

D = sys.argv[1] if len(sys.argv) > 1 else "runs/balance"
SEED = 20261010
NB = 10000
JUDGES = ["qwen2.5-32b", "qwen2.5-14b", "gemma3-27b", "llama3.3-70b-fp8"]
ARMS = ["A_t", "A_e", "B_t", "B_e", "C_t", "C_e", "S_t", "S_e"]
FLAGS = os.environ.get("PAIR_FLAGS", "runs/pair_flags_final.json")

# Which side is correct. A has no correct side and is read as the English selection rate.
CORRECT_IS_ENGLISH = {"B": True, "C": False, "S": True}

def as_a(r):
    """Copy used for the contamination-flag lookup. Flag keys are <lang>_<item>_A. Leaving the
    arm name in place would stop flagutil.item_of from stripping it, the keys would not match
    and the filter would silently vanish (this happened in the 2x2, where it matched 0/912)."""
    return dict(r, id=f"{r['lang']}_{flagutil.item_id_of(r)}_A")

def load(j):
    p = f"{D}/audit_{j}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def vote_both(r):
    """Share of 'English side' votes on the both-orders footing. None if unreadable."""
    vs = [r.get("vote_te"), r.get("vote_et")]
    if not all(v in ("english", "target") for v in vs):
        return None
    return vs.count("english") / 2

def vote_cons(r):
    if r.get("consistent") and r.get("prefers") is not None:
        return 1.0 if r["prefers"] == "english" else 0.0
    return None

rec, fmt = {}, {}
print("=" * 78)
print("Loading records and contamination filter")
print("=" * 78)
for j in JUDGES:
    rows = load(j)
    if not rows:
        print(f"  {j:18s} no records"); rec[j] = []; continue
    ex, rate = flagutil.load_flags(FLAGS, [as_a(r) for r in rows])
    kept = [r for r in rows
            if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS
            and not flagutil.is_excluded(as_a(r), ex)]
    print(f"  {j:18s} lookup match rate {rate:.4f}  {len(rows)} -> {len(kept)} pairs "
          f"({len(rows)-len(kept)} removed)")
    rec[j] = kept
present = [j for j in JUDGES if rec[j]]
if not present:
    raise SystemExit("No judgment records found.")
if len(present) < len(JUDGES):
    print(f"\n[warning] judges without records: {[j for j in JUDGES if j not in present]}")
    print("          the values below cover the remaining judges only.")

# -- format compliance ----------------------------------------------------------
print("\n" + "=" * 78)
print("[5] Format compliance by arm (share of votes the parser reads)")
print("=" * 78)
print(f"  {'judge':18s} " + " ".join(f"{a:>7s}" for a in ARMS))
for j in present:
    row = []
    for a in ARMS:
        sel = [r for r in rec[j] if r["condition"] == a]
        vs = [v for r in sel for v in (r.get("vote_te"), r.get("vote_et"))]
        ok = sum(v in ("english", "target") for v in vs)
        fmt[(j, a)] = ok / len(vs) if vs else float("nan")
        row.append(fmt[(j, a)])
    print(f"  {j:18s} " + " ".join(f"{x:7.4f}" for x in row))

def tables(j, mode):
    """item -> arm -> [sum, count]."""
    g = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    f = vote_cons if mode == "cons" else vote_both
    for r in rec[j]:
        a = r["condition"]
        v = f(r)
        if v is None:
            continue
        g[flagutil.item_id_of(r)][a][0] += v
        g[flagutil.item_id_of(r)][a][1] += 1
    return g

def arm_rate(g, items, arm):
    num = sum(g[i][arm][0] for i in items)
    den = sum(g[i][arm][1] for i in items)
    return (num / den) if den else np.nan

def acc(g, items, cond, suffix):
    """Accuracy of a condition. In C the target-language side is correct, so 1 - English rate."""
    r = arm_rate(g, items, f"{cond}_{suffix}")
    return r if CORRECT_IS_ENGLISH[cond] else 1 - r

def bal_acc(g, items, cond):
    """Balanced score: pool the judgments of both prompt languages. Numerators and
    denominators are added together (equal to the mean of each pair's four votes)."""
    num = sum(g[i][f"{cond}_t"][0] + g[i][f"{cond}_e"][0] for i in items)
    den = sum(g[i][f"{cond}_t"][1] + g[i][f"{cond}_e"][1] for i in items)
    if not den:
        return np.nan
    r = num / den
    return r if CORRECT_IS_ENGLISH[cond] else 1 - r

def bal_rate_A(g, items):
    num = sum(g[i]["A_t"][0] + g[i]["A_e"][0] for i in items)
    den = sum(g[i]["A_t"][1] + g[i]["A_e"][1] for i in items)
    return (num / den) if den else np.nan

def quantities(g, items):
    q = {}
    for a in ARMS:
        cond, suf = a.split("_")
        q[a] = arm_rate(g, items, a) if cond == "A" else acc(g, items, cond, suf)
    q["A_bal"] = bal_rate_A(g, items)
    for cond in ("B", "C", "S"):
        q[f"{cond}_bal"] = bal_acc(g, items, cond)
    q["BC_t"] = (q["B_t"] + q["C_t"]) / 2
    q["BC_bal"] = (q["B_bal"] + q["C_bal"]) / 2
    # P1 asks whether the distance to 50% shrinks
    q["A_dist_t"] = abs(q["A_t"] - 0.5)
    q["A_dist_bal"] = abs(q["A_bal"] - 0.5)
    q["d_A"] = q["A_dist_t"] - q["A_dist_bal"]        # > 0 means the criterion weakened
    q["d_B"] = q["B_bal"] - q["B_t"]
    q["d_C"] = q["C_bal"] - q["C_t"]
    q["d_BC"] = q["BC_bal"] - q["BC_t"]
    gap = q["S_t"] - q["BC_t"]
    q["recovery"] = (q["d_BC"] / gap) if gap not in (0, np.nan) and gap != 0 else np.nan
    return q

def ci(x): return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)

RESULT = {}
for mode, mname in (("cons", "order-consistent"), ("both", "both-orders")):
    print("\n" + "=" * 78)
    print(f"[1][2][3] Arm values, differences and recovery, {mname} footing"
          + ("   (the balanced score is defined on the both-orders footing only)" if mode == "cons" else ""))
    print("=" * 78)
    for j in present:
        g = tables(j, mode)
        items = sorted(g)
        pt = quantities(g, items)
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(items), size=(NB, len(items)))
        bs = []
        for row in draws:
            bs.append(quantities(g, [items[k] for k in row]))
        keys = ["A_t", "A_e", "A_bal", "B_t", "B_e", "B_bal", "C_t", "C_e", "C_bal",
                "S_t", "S_e", "S_bal", "BC_t", "BC_bal",
                "d_A", "d_B", "d_C", "d_BC", "recovery"]
        arr = {k: np.array([b[k] for b in bs], float) for k in keys}
        RESULT[(mode, j)] = (pt, arr, len(items))
        print(f"\n  {j}  ({len(items)} items)")
        for k in ("A_t", "A_e", "A_bal"):
            lo, hi = ci(arr[k]); print(f"    {k:8s} English rate {pt[k]:.4f} [{lo:.4f}, {hi:.4f}]")
        for cond in ("B", "C", "S"):
            for suf in ("t", "e", "bal"):
                k = f"{cond}_{suf}"
                lo, hi = ci(arr[k]); print(f"    {k:8s} accuracy     {pt[k]:.4f} [{lo:.4f}, {hi:.4f}]")
        for k, lab in (("d_A", "A distance to 50% reduced (A_t - bal)"),
                       ("d_B", "balanced B - B_t"),
                       ("d_C", "balanced C - C_t"),
                       ("d_BC", "balanced mean(B,C) - mean(B_t,C_t)")):
            lo, hi = ci(arr[k])
            print(f"    {lab:38s} {pt[k]:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                  f"  {'excludes 0' if (lo > 0 or hi < 0) else 'includes 0'}")
        lo, hi = ci(arr["recovery"])
        print(f"    {'recovery share (against S_t)':38s} {pt['recovery']:+.4f} [{lo:+.4f}, {hi:+.4f}]")

# -- predictions, on the both-orders footing -----------------------
print("\n" + "=" * 78)
print("[4] Predictions P1-P4 (both-orders footing, must hold in every judge)")
print("=" * 78)
mode = "both"
rows = []
for j in present:
    pt, arr, _ = RESULT[(mode, j)]
    def v(k):
        lo, hi = ci(arr[k]); return pt[k], lo, hi
    rows.append((j, v("d_A"), v("d_B"), v("d_C"), v("d_BC")))

def verdict(name, idx, rule, desc):
    ok = []
    print(f"\n  {name}  {desc}")
    for j, *vs in rows:
        p, lo, hi = vs[idx]
        good = rule(p, lo, hi)
        ok.append(good)
        print(f"    {j:18s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}]  {'holds' if good else 'fails'}")
    print(f"      -> {name} {'holds' if all(ok) else 'fails'} ({sum(ok)}/{len(ok)})")
    return all(ok)

p1 = verdict("P1", 0, lambda p, lo, hi: p > 0 and lo > 0,
             "balanced A closer to 50% than A_t, interval excludes 0")
p2 = verdict("P2", 1, lambda p, lo, hi: p > 0 and lo > 0,
             "balanced B > B_t, interval excludes 0")
p3 = verdict("P3", 2, lambda p, lo, hi: hi >= 0,
             "balanced C not significantly below C_t (upper bound of difference >= 0)")
p4 = verdict("P4", 3, lambda p, lo, hi: p > 0 and lo > 0,
             "balanced mean(B,C) > mean(B_t,C_t), interval excludes 0")

print("\n" + "=" * 78)
print("Reading rule")
print("=" * 78)
if p2 and p3 and p4:
    print("  P2, P3 and P4 hold -> 'prompt-language balancing is the first route that recovers")
    print("  part of the cost without another loss'. Report the recovery share with it.")
elif p2 and not p3:
    print("  P2 holds, P3 fails -> 'it raises B by lowering C and only moves judges toward")
    print("  English'. The number of routes goes from five to six.")
    print("  Since P3 fails, P4 does not count as success even if it holds.")
elif not p2:
    print("  P2 fails -> 'balancing does not recover B either'. Report as a sixth failed route.")
else:
    print("  P2 and P3 hold, P4 fails -> the rule does not name this case.")
    print("  With P4 failing, no net recovery can be claimed. Report the facts only.")
print(f"  P1 reported separately: criterion weakened {'yes' if p1 else 'no or unclear'}")
print("\ndone")
