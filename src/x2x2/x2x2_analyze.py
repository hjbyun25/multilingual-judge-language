"""Analysis of the question-language x instruction-language 2x2 (Appendix G.2).

Computes the three predictions P1 to P3 and applies the reading rule printed at the end.

Cells  question / instruction
  Q0I0  target / target      (1)
  Q0I1  target / English     (2)  same cell as the reversal's X0, judged again in this run
  Q1I0  English / target     (3)  the key cell
  Q1I1  English / English    (4)  same cell as X1, judged again

Measure: selection of the English response, on both footings, never mixed.
  cons  order-consistent pairs only, so the denominator differs by cell
  both  every valid pair, a pair decided differently in the two orders counting 0.5
Intervals: 10,000 item-clustered bootstrap resamples.

Effects
  prompt effect, target instruction   = (3) - (1)
  prompt effect, English instruction  = (4) - (2)
  instruction effect, target question = (2) - (1)
  instruction effect, English question = (4) - (3)
Predictions: P1 (3)-(1) > 0 with an interval excluding zero in every judge and language,
P2 (3)-(1) >= half of (4)-(2), P3 both instruction effects smaller in size than the matching
prompt effect. Format gate: a target-instruction cell fails when its parse rate is 0.05 or more
below the English-instruction cell with the same question.
Usage:  python3 src/x2x2/x2x2_analyze.py runs/x2x2
"""
import json, sys, collections, os
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flagutil

# Two things the reversal analysis applies are applied here too, or cells (2) and (4) would not
# match X0 and X1.
#   * The contamination filter, looked up through flagutil. Looking up raw ids carries the cell
#     suffix (_Q0I0 and so on), matches nothing, and silently removes the filter.
#   * Order-consistent decisions with prefers (the wider parser). narrow_* is not used.
# Item 273 is already removed when the pairs are built.
FLAGS_PATH = os.environ.get("PAIR_FLAGS", "runs/pair_flags_final.json")
if not os.path.exists(FLAGS_PATH):
    alt = "runs/mcpair/pair_flags_final.json"
    FLAGS_PATH = alt if os.path.exists(alt) else FLAGS_PATH

def as_a(r):
    """A copy whose id is put in condition-A form for the flag lookup. flagutil strips only the
    condition suffixes it knows (A/B/C/P/X0/X1/X3a...), so a cell name such as Q0I0 would give
    the key de_1041_Q0I0_A and match nothing. That happened, and the match-rate check in
    flagutil.load_flags caught it. A contamination flag belongs to the response pair, not the
    condition, so the A key is the right one."""
    return dict(r, id=f"{r['lang']}_{flagutil.item_id_of(r)}_A")

D = sys.argv[1] if len(sys.argv) > 1 else "runs/x2x2"
SEED = 20261009
B = 10000
# The design uses three judges from different families and, where possible, all five
# judges of the reversal. qwen2.5-14b, one of those five, was judged in a later run of its own.
# P1 to P3 are claims about every judge and language, so the verdicts cover all four.
JUDGES = ["qwen2.5-32b", "qwen2.5-14b", "gemma3-27b", "llama3.3-70b-fp8"]
LANGS = ["de", "ja", "ko"]
CELLS = ["Q0I0", "Q0I1", "Q1I0", "Q1I1"]
NAME = {"Q0I0": "(1) tgt/tgt", "Q0I1": "(2) tgt/en",
        "Q1I0": "(3) en/tgt", "Q1I1": "(4) en/en"}

def load(j):
    p = f"{D}/audit_{j}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

rec = {}
EXCL = None
for j in JUDGES:
    all_rows = load(j)
    if not all_rows:
        rec[j] = []; continue
    probe = [as_a(r) for r in all_rows]
    # load_flags reports the match rate and stops below 90%. Building the set by hand lets the
    # filter vanish silently, which is how the first pass caught zero pairs.
    ex, rate = flagutil.load_flags(FLAGS_PATH, probe)
    EXCL = ex
    kept = [r for r in all_rows
            if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS
            and not flagutil.is_excluded(as_a(r), ex)]
    print(f"  {j:18s} flag match rate {rate:.4f}, after filter and item 273: "
          f"{len(all_rows)} -> {len(kept)} pairs ({len(all_rows)-len(kept)} removed)")
    rec[j] = kept
present = [j for j in JUDGES if rec[j]]
if not present:
    raise SystemExit("no judgment records")
if len(present) < len(JUDGES):
    print(f"[warning] judges without records: {[j for j in JUDGES if j not in present]}")
    print("          the numbers below cover the others only\n")

print(f"judges {len(present)}, languages {LANGS}, cells {CELLS}")
for j in present:
    c = collections.Counter(r["condition"] for r in rec[j])
    print(f"  {j:18s} {dict(sorted(c.items()))}")

# -- Format compliance ---------------------------------------------------------
# audit_tmpl.py keeps only part of the raw text, so the share of votes the parser could read
# stands in for the single-letter rate, and the label says so.
print("\n" + "=" * 74)
print("[1] format compliance per cell (share of votes the parser read)")
print("=" * 74)
fmt = {}
for j in present:
    for lang in LANGS:
        for c in CELLS:
            sel = [r for r in rec[j] if r["lang"] == lang and r["condition"] == c]
            if not sel: continue
            vs = [v for r in sel for v in (r.get("vote_te"), r.get("vote_et"))]
            ok = sum(v in ("english", "target") for v in vs)
            fmt[(j, lang, c)] = ok / len(vs) if vs else float("nan")
print(f"  {'judge':18s} {'lang':4s} " + " ".join(f"{NAME[c]:>12s}" for c in CELLS))
for j in present:
    for lang in LANGS:
        row = [fmt.get((j, lang, c), float('nan')) for c in CELLS]
        print(f"  {j:18s} {lang:4s} " + " ".join(f"{x:12.4f}" for x in row))

# Gate: each target-instruction cell against the English-instruction cell with the same question
print("\n[2] format gate, a cell fails when 0.05 or more below the English-instruction cell")
PAIRS = [("Q0I0", "Q0I1"), ("Q1I0", "Q1I1")]
failed = set()
for j in present:
    for lang in LANGS:
        for tgt, en in PAIRS:
            a, b = fmt.get((j, lang, tgt)), fmt.get((j, lang, en))
            if a is None or b is None: continue
            d = a - b
            bad = d <= -0.05
            if bad: failed.add((j, lang, tgt))
            print(f"  {j:18s} {lang:3s} {tgt} {a:.4f} vs {en} {b:.4f}  diff {d:+.4f}  "
                  f"{'fail' if bad else 'pass'}")
n_cells = len(present) * len(LANGS) * 2
print(f"\n  target-instruction cells {n_cells}: failed {len(failed)}, passed {n_cells-len(failed)}")

# -- Selection rates and effects ---------------------------------------------
def rate_tables(rows, mode):
    """item -> [English selections, denominator]"""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        it = flagutil.item_id_of(r)
        if mode == "cons":
            if r.get("consistent") and r.get("prefers") is not None:
                g[it][0] += r["prefers"] == "english"; g[it][1] += 1
        else:
            vs = [r.get("vote_te"), r.get("vote_et")]
            if all(v in ("english", "target") for v in vs):
                g[it][0] += vs.count("english") / 2; g[it][1] += 1
    return g

def boot(gs, seed=SEED):
    its = sorted(set().union(*[set(g) for g in gs]))
    N = [np.array([g.get(i, [0, 0])[0] for i in its], float) for g in gs]
    Dn = [np.array([g.get(i, [0, 0])[1] for i in its], float) for g in gs]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(its), [1 / len(its)] * len(its), size=B)
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = np.array([n.sum() / d.sum() if d.sum() > 0 else np.nan
                       for n, d in zip(N, Dn)])
        bs = np.stack([(w @ n) / (w @ d) for n, d in zip(N, Dn)], 1)
    ok = np.isfinite(bs).all(1)
    if not ok.all():
        print(f"    [warn] {int((~ok).sum())}/{B} resamples had a zero denominator and were dropped")
    return pt, bs[ok], len(its)

def ci(x): return np.percentile(x, 2.5), np.percentile(x, 97.5)

EFFECTS = [("prompt effect, tgt instruction (3)-(1)", "Q1I0", "Q0I0"),
           ("prompt effect, en instruction (4)-(2)", "Q1I1", "Q0I1"),
           ("instruction effect, tgt question (2)-(1)", "Q0I1", "Q0I0"),
           ("instruction effect, en question (4)-(3)", "Q1I1", "Q1I0")]

results = {}
for mode, mname in (("cons", "order-consistent"), ("both", "both orders")):
    print("\n" + "=" * 74)
    print(f"[3] English selection and effects, {mname}")
    print("=" * 74)
    for j in present:
        for lang in LANGS:
            gs = [rate_tables([r for r in rec[j]
                               if r["lang"] == lang and r["condition"] == c], mode)
                  for c in CELLS]
            pt, bs, nit = boot(gs)
            I = {c: i for i, c in enumerate(CELLS)}
            print(f"\n  {j} / {lang}  (items {nit})")
            for c in CELLS:
                lo, hi = ci(bs[:, I[c]])
                print(f"    {NAME[c]:12s} {pt[I[c]]:.4f} [{lo:.4f}, {hi:.4f}]")
            for label, x, y in EFFECTS:
                d = bs[:, I[x]] - bs[:, I[y]]
                lo, hi = ci(d)
                p = pt[I[x]] - pt[I[y]]
                excl = (lo > 0) or (hi < 0)
                results[(mode, j, lang, label)] = (p, lo, hi, excl)
                print(f"    {label:32s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                      f"  {'excludes 0' if excl else 'includes 0'}")

# -- Predictions ---------------------------------------------------------------
print("\n" + "=" * 74)
print("[4] predictions P1, P2, P3")
print("=" * 74)
for mode, mname in (("cons", "order-consistent"), ("both", "both orders")):
    print(f"\n{mname}")
    k1 = EFFECTS[0][0]
    k2 = EFFECTS[1][0]
    k3a = EFFECTS[2][0]
    k3b = EFFECTS[3][0]
    cells = [(j, l) for j in present for l in LANGS]
    # P1: (3)-(1) > 0 with an interval excluding zero in every judge x language
    p1 = [(j, l, *results[(mode, j, l, k1)]) for j, l in cells]
    ok1 = [x for x in p1 if x[2] > 0 and x[5]]
    print(f"  P1  (3)-(1) > 0, interval excludes 0: {len(ok1)}/{len(p1)} judge x language")
    for j, l, p, lo, hi, e in p1:
        print(f"        {j:18s} {l:3s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'holds' if (p > 0 and e) else ('sign only' if p > 0 else 'opposite sign')}")
    print(f"      -> P1 {'holds' if len(ok1) == len(p1) else 'fails'}")
    # P2: (3)-(1) at least half of (4)-(2)
    p2 = []
    for j, l in cells:
        a = results[(mode, j, l, k1)][0]; b = results[(mode, j, l, k2)][0]
        p2.append((j, l, a, b, (a >= 0.5 * b) if b > 0 else None))
    ok2 = [x for x in p2 if x[4]]
    print(f"  P2  (3)-(1) >= half of (4)-(2): {len(ok2)}/{len(p2)}")
    for j, l, a, b, o in p2:
        r = (a / b) if b else float("nan")
        print(f"        {j:18s} {l:3s} (3)-(1)={a:+.4f}  (4)-(2)={b:+.4f}  share {r:+.3f} "
              f"{'holds' if o else ('undefined, (4)-(2) <= 0' if o is None else 'fails')}")
    print(f"      -> P2 {'holds' if len(ok2) == len(p2) else 'fails'}")
    # P3: both instruction effects smaller in size than the matching prompt effect
    p3 = []
    for j, l in cells:
        i1 = abs(results[(mode, j, l, k3a)][0]); i2 = abs(results[(mode, j, l, k3b)][0])
        pr1 = abs(results[(mode, j, l, k1)][0]); pr2 = abs(results[(mode, j, l, k2)][0])
        p3.append((j, l, i1 < pr1 and i2 < pr2, i1, pr1, i2, pr2))
    ok3 = [x for x in p3 if x[2]]
    print(f"  P3  |instruction effect| < |prompt effect|: {len(ok3)}/{len(p3)}")
    for j, l, o, i1, pr1, i2, pr2 in p3:
        print(f"        {j:18s} {l:3s} |(2)-(1)|={i1:.4f} vs |(3)-(1)|={pr1:.4f}, "
              f"|(4)-(3)|={i2:.4f} vs |(4)-(2)|={pr2:.4f}  {'holds' if o else 'fails'}")
    print(f"      -> P3 {'holds' if len(ok3) == len(p3) else 'fails'}")
print("\ndone. The reading rule is applied to the verdicts above.")
