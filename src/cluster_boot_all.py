"""Item-clustered bootstrap intervals and both-orders rates (Appendix B.2, Tables 1 and 6, Figures 4 and 6).

Run from the release root, next to runs/ and src/:  python3 src/cluster_boot_all.py
The same item recurs across 23 languages and four conditions, so intervals resample items
(10,000 draws). Comparisons on shared items resample both arms with the same draw.
'cons' is the order-consistent rate used in the paper. 'both' counts a pair decided
differently in the two orders as a tie (0.5).
"""
import json, collections, glob, os, sys, importlib.util
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import flagutil
B = 10000
FL = json.load(open("runs/pair_flags_final.json"))
EX = {k for k, v in FL.items() if v.get("excluded")}
def item(r): return flagutil.item_id_of(r)
def keep(r): return item(r) not in flagutil.EXCLUDE_ITEMS and not flagutil.is_excluded(r, EX)
def load(p): return [json.loads(l) for l in open(p)]
def agg(rows, mode):
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        vs = [r.get("vote_te"), r.get("vote_et")]
        if mode == "cons":
            if r.get("consistent") and r.get("prefers") is not None:
                g[item(r)][0] += r["prefers"] == "english"; g[item(r)][1] += 1
        elif all(v in ("english", "target") for v in vs):
            g[item(r)][0] += sum(v == "english" for v in vs) / 2; g[item(r)][1] += 1
    return g
def boot(gs, seed):
    rng = np.random.default_rng(seed)
    its = sorted(set().union(*[set(g) for g in gs]))
    N = [np.array([g.get(i, [0, 0])[0] for i in its], float) for g in gs]
    D = [np.array([g.get(i, [0, 0])[1] for i in its], float) for g in gs]
    w = rng.multinomial(len(its), [1 / len(its)] * len(its), size=B)
    # Items with no usable pair in one arm have denominator 0 there. A draw made only of such
    # items has no rate. Such draws are dropped and counted, never passed on as NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = np.array([n.sum() / d.sum() if d.sum() > 0 else np.nan for n, d in zip(N, D)])
        bs = np.stack([(w @ n) / (w @ d) for n, d in zip(N, D)], 1)
    ok = np.isfinite(bs).all(1)
    if not ok.all():
        print(f"  [warn] {int((~ok).sum())} of {B} draws had a zero denominator and were dropped")
    return pt, bs[ok]
def ci(x): return np.percentile(x, 2.5), np.percentile(x, 97.5)
pc = lambda x: f"{x*100:.2f}"

print("[1] Condition A per configuration (order-consistent rate and both-orders rate)")
M = {}
for p in sorted(glob.glob("runs/judges_filtered/audit_*.jsonl")):
    j = os.path.basename(p)[6:-6]
    if j.endswith(("-s0", "-s1")): continue
    rows = [r for r in load(p) if item(r) not in flagutil.EXCLUDE_ITEMS]
    M[j] = {}
    for c in "ABCP":
        R = [r for r in rows if r["condition"] == c]
        pt, bs = boot([agg(R, "cons"), agg(R, "both")], 11)
        M[j][c] = (pt, bs)
    (pt, bs) = M[j]["A"]
    print(f"  {j:24s} cons {pc(pt[0])} [{pc(ci(bs[:,0])[0])}, {pc(ci(bs[:,0])[1])}]   both {pc(pt[1])} [{pc(ci(bs[:,1])[0])}, {pc(ci(bs[:,1])[1])}]")

print("\n[2] Size steps, paired difference small - large (points)")
for mode, k in (("cons", 0), ("both", 1)):
    for s, l in [("qwen2.5-7b","qwen2.5-14b"),("qwen2.5-14b","qwen2.5-32b"),("qwen3-4b-inst","qwen3-32b"),("gemma3-12b","gemma3-27b"),("r1-distill-14b","r1-distill-32b")]:
        gs = [agg([r for r in load(f"runs/judges_filtered/audit_{j}.jsonl") if item(r) not in flagutil.EXCLUDE_ITEMS and r["condition"]=="A"], mode) for j in (s, l)]
        pt, bs = boot(gs, 1); d = bs[:,0]-bs[:,1]
        print(f"  {mode} {s:15s} -> {l:15s} {(pt[0]-pt[1])*100:+.2f} [{ci(d)[0]*100:+.2f}, {ci(d)[1]*100:+.2f}]")

print("\n[3] Prompt-language reversal and comparison languages (points)")
spec = importlib.util.spec_from_file_location("x3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "x3_final.py"))
x3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(x3)
arms = ["X0", "X1", "X0@1", "X1@1", "X3a", "X3b"]
for mode in ("cons", "both"):
    for j in x3.JUDGES:
        gs = [agg([r for r in load(x3.SRC[a][j]) if r.get("condition") == x3.ARM.get(a, a) and keep(r)], mode) for a in arms]
        pt, bs = boot(gs, 7); I = {a: i for i, a in enumerate(arms)}
        out = []
        for a, b in [("X1","X0"),("X1@1","X0@1"),("X0","X3a"),("X0","X3b")]:
            d = bs[:,I[a]]-bs[:,I[b]]; out.append(f"{a}-{b} {(pt[I[a]]-pt[I[b]])*100:+.2f} [{ci(d)[0]*100:+.2f}, {ci(d)[1]*100:+.2f}]")
        print(f"  {mode} {j:17s} " + "  ".join(out))

print("\n[4] Accuracy cost on the retranslation items, same-language minus B, and C minus same-language")
ids = {json.loads(l)["id"] for l in open("runs/debias_m1v2_uniq.jsonl")}
for j in ["qwen2.5-32b","gemma3-27b","llama3.3-70b-fp8","gpt-oss-120b","gemini-2.5-flash","claude-haiku-4.5"]:
    seen, R = set(), []
    for p in (f"runs/judges/audit_{j}.jsonl", f"runs/debias/audit_{j}-m0s.jsonl"):
        for r in load(p):
            if r["id"] in seen or r["id"] in EX or r["id"] not in ids or r.get("condition") not in ("B","C","S") or not r.get("valid"): continue
            seen.add(r["id"]); R.append(r)
    pt, bs = boot([agg([r for r in R if r["condition"]==c], "cons") for c in "BCS"], 3)
    loss = bs[:,2]-bs[:,0]; gain = (1-bs[:,1])-bs[:,2]
    print(f"  {j:17s} loss on B {pt[2]-pt[0]:+.3f} [{ci(loss)[0]:+.3f}, {ci(loss)[1]:+.3f}]   C gain {(1-pt[1])-pt[2]:+.3f} [{ci(gain)[0]:+.3f}, {ci(gain)[1]:+.3f}]")

print("\n[5] Three-way split of condition-A pairs, 14 judges above 0.75 accuracy pooled")
SEL = ["gpt-oss-120b","claude-haiku-4.5","gemini-2.5-flash","bllossom-qwen-32b","r1-distill-32b","qwen3-32b","qwen2.5-32b",
       "r1-distill-32b-nt","bllossom-qwen-32b-nt","qwen2.5-14b","qwen3-4b-inst","gemma3-27b","gemma3-12b","llama3.3-70b-fp8"]
tot = collections.Counter(); worst = 0.0
for j in SEL:
    C = collections.Counter()
    for r in load(f"runs/judges_filtered/audit_{j}.jsonl"):
        if item(r) in flagutil.EXCLUDE_ITEMS or r["condition"] != "A": continue
        vs = [r.get("vote_te"), r.get("vote_et")]
        if not all(v in ("english", "target") for v in vs): continue
        C["target" if vs == ["target","target"] else "english" if vs == ["english","english"] else "order"] += 1
    worst = max(worst, C["english"] / sum(C.values())); tot += C
n = sum(tot.values())
print("  " + "  ".join(f"{k} {tot[k]/n*100:.1f}%" for k in ("target","order","english")) + f"   max per-judge stable English {worst*100:.2f}%")

print("\n[6] French design, target-language prompt (Y0), per target language, nine judges pooled")
from scipy.stats import spearmanr
# The French-design pairs are new translations of the same items, so the pair filters are
# applied through their item flags (the condition suffix normalised to A), as in every
# experiment that reuses the condition-A items. This keeps the pivot design on the same
# basis as the benchmark reversal.
PV_EX, _ = flagutil.load_flags("runs/pair_flags_final.json",
                               [r for p in glob.glob("runs/judges_pivot/audit_*.jsonl") for r in load(p)])
def perlang(files, cond):
    C = collections.defaultdict(lambda: [0, 0])
    for p in files:
        for r in load(p):
            if r["condition"] != cond or item(r) in flagutil.EXCLUDE_ITEMS: continue
            if flagutil.is_excluded(r, PV_EX): continue
            if r.get("consistent") and r.get("prefers") is not None:
                C[r["lang"]][0] += r["prefers"] == "english"; C[r["lang"]][1] += 1
    return {l: k / n for l, (k, n) in C.items()}
PJ = sorted(os.path.basename(p)[6:-6] for p in glob.glob("runs/judges_pivot/audit_*.jsonl"))
pv = perlang([f"runs/judges_pivot/audit_{j}.jsonl" for j in PJ], "Y0")
for l, v in sorted(pv.items(), key=lambda x: x[1]): print(f"  {l:9s} {v:.4f}")
A9 = perlang([f"runs/judges_filtered/audit_{j}.jsonl" for j in PJ], "A")
L = sorted(set(pv) & set(A9)); r = spearmanr([pv[l] for l in L], [A9[l] for l in L])
print(f"  Spearman with condition A of the benchmark design, same {len(PJ)} judges, {len(L)} languages: {r.statistic:.3f} (p = {r.pvalue:.3f})")
