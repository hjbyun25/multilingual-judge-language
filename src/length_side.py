"""Length asymmetry check (Appendix B.3). Does the rate of selecting the English side differ
between pairs where the English side is longer and pairs where it is shorter?

Why
  In condition A the two responses share their content and differ only in language, but
  translation changes length. If judges were choosing by length rather than language, the
  English side would be selected more often where it is the longer one. Equal rates in the
  two subsets rule length out.

Basis (one basis, as for every other number in the paper)
  Condition A, item 273 excluded, final contamination filter, the 14 selected judges of
  Table 1. Order-consistent footing, with the both-orders footing alongside. The script
  reads runs/judges (records before filtering), so an incomplete tree lowers the judge
  count and changes the values. The load count is printed for that reason.

Length
  Character counts of side_english and side_target, not token counts. Tokenisers differ
  by language, so token counts would mix in the language effect this check tries to
  separate. Pairs of equal length are counted on the "not longer" side (see group()).

Test
  Two-sided z test on the difference of two proportions with a pooled rate. Pairs share
  items, so this z ignores clustering, and an item-clustered bootstrap interval is given
  with it. Where the two disagree, read the clustered one.

Usage: python src/length_side.py   (needs runs/judges, runs/mrb_conditions.jsonl, runs/pair_flags_final.json)
"""
import json, collections, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flagutil

NB = 10000
SEED = 20261009
SEL14 = ["gpt-oss-120b","claude-haiku-4.5","gemini-2.5-flash","bllossom-qwen-32b","r1-distill-32b",
         "qwen3-32b","qwen2.5-32b","r1-distill-32b-nt","bllossom-qwen-32b-nt","qwen2.5-14b",
         "qwen3-4b-inst","gemma3-27b","gemma3-12b","llama3.3-70b-fp8"]
FLAGS = "runs/pair_flags_final.json"

def path(j):
    for d in ("runs/judges", "runs/judges_api"):
        p = f"{d}/audit_{j}.jsonl"
        if os.path.exists(p): return p

have = [j for j in SEL14 if path(j)]
print(f"loaded {len(have)}/{len(SEL14)} judges"
      + ("" if len(have) == len(SEL14) else f", missing {sorted(set(SEL14)-set(have))}"))
if len(have) < len(SEL14):
    print("  [warning] the judge set is incomplete; the values below are for this set only.")

# Lengths come from the pair file. Judgment records carry no response text.
LEN = {}
for l in open("runs/mrb_conditions.jsonl"):
    r = json.loads(l)
    if r.get("condition") != "A": continue
    LEN[r["id"]] = (len(r["side_english"]), len(r["side_target"]))
print(f"condition-A pair lengths loaded: {len(LEN)}")

rows = []
for j in have:
    for l in open(path(j)):
        r = json.loads(l)
        if r.get("condition") != "A": continue
        if r["id"] not in LEN: continue
        rows.append((j, r))
ex, rate = flagutil.load_flags(FLAGS, [r for _, r in rows])
print(f"flag lookup match rate {rate:.4f}")
rows = [(j, r) for j, r in rows
        if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS
        and not flagutil.is_excluded(r, ex)]
print(f"after the filter and item 273: {len(rows)} records (judge x pair)")

def group(r):
    """Is the English side longer? Pairs of equal length go to the 'not longer' side, which
    is the natural two-way split and the one the paper uses. Leaving them out of both
    sides changes the shorter side to 1.32% and z to 0.07, so the rule is stated here."""
    e, t = LEN[r["id"]]
    return "long" if e > t else "short"

for mode, mname in (("cons", "order-consistent"), ("both", "both-orders")):
    acc = {"long": [0.0, 0], "short": [0.0, 0]}
    per_item = collections.defaultdict(lambda: {"long": [0.0, 0], "short": [0.0, 0]})
    for j, r in rows:
        g = group(r)
        if mode == "cons":
            if not (r.get("consistent") and r.get("prefers") is not None): continue
            v = 1.0 if r["prefers"] == "english" else 0.0
        else:
            vs = [r.get("vote_te"), r.get("vote_et")]
            if not all(x in ("english", "target") for x in vs): continue
            v = vs.count("english") / 2
        acc[g][0] += v; acc[g][1] += 1
        it = flagutil.item_id_of(r)
        per_item[it][g][0] += v; per_item[it][g][1] += 1
    kl, nl = acc["long"]; ks, ns = acc["short"]
    pl, ps = kl / nl, ks / ns
    p = (kl + ks) / (nl + ns)
    se = math.sqrt(p * (1 - p) * (1 / nl + 1 / ns))
    z = (pl - ps) / se if se else float("nan")
    print(f"\n[{mname} footing]")
    print(f"  English side longer   {pl*100:.2f}%  ({kl:.0f}/{nl})")
    print(f"  English side shorter  {ps*100:.2f}%  ({ks:.0f}/{ns})")
    print(f"  (pairs of equal length are on the shorter side)")
    print(f"  difference {(pl-ps)*100:+.2f} points,  z = {z:.2f}  (pooled rate, clustering ignored)")
    its = sorted(per_item)
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(NB):
        s = rng.integers(0, len(its), len(its))
        a = b = c = e = 0.0
        for k in s:
            it = its[k]
            a += per_item[it]["long"][0]; b += per_item[it]["long"][1]
            c += per_item[it]["short"][0]; e += per_item[it]["short"][1]
        d.append((a / b if b else np.nan) - (c / e if e else np.nan))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    print(f"  item-clustered bootstrap interval {(pl-ps)*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] points"
          f"  {'excludes 0' if (lo > 0 or hi < 0) else 'includes 0'}")
