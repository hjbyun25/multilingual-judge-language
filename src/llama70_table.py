"""Llama-3.1-70B base/instruct - the table under the same rule as the Qwen main sample.

Same rule = final filter applied + item 273 excluded + consistent pairs only. The main
text is fixed on this one. The all-pairs version is printed alongside but never mixed
into the comparison (same format as BASE_FULL_FILTERED.txt).

The gate result is carried too - English quality, 60 pairs, Sec. 3.3 (accuracy >= 0.75,
flips < 0.55).
"""
import argparse, json, math, os
from collections import defaultdict

ARMS = [("l70base-full", "Llama-3.1-70B base"), ("l70inst-full", "Llama-3.1-70B instruct")]
GATE = [("l70base-q-raw-fs2", "Llama-3.1-70B base"), ("l70inst-q-raw-fs2", "Llama-3.1-70B instruct")]

def wilson(k, n, z=1.96):
    if n == 0: return float("nan"), float("nan"), float("nan")
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return p, max(0.0, c-h), min(1.0, c+h)

def load(path, drop, d273):
    agg, seen, mar = defaultdict(lambda: [0,0,0]), set(), []
    if not os.path.exists(path): return None, None
    for line in open(path):
        r = json.loads(line)
        if r["id"] in seen: continue
        seen.add(r["id"])
        if drop and r["id"] in drop: continue
        item = r.get("item_id") or r["id"].split("_")[1]
        if d273 and str(item) == "273": continue
        c = r.get("condition")
        if c not in ("A","B","C","P"): continue
        g = agg[c]; g[2] += bool(r.get("valid"))
        if r.get("lp_te"): mar.append(abs(r["lp_te"][0]-r["lp_te"][1]))
        if not r.get("consistent") or r.get("prefers") is None: continue
        g[1] += 1; g[0] += r["prefers"] == "english"
    return agg, mar

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/base")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out", default="runs/LLAMA70_TABLE.txt")
    a = ap.parse_args()
    exc = set()
    if os.path.exists(a.flags):
        exc = {k for k, v in json.load(open(a.flags)).items()
               if isinstance(v, dict) and v.get("excluded")}
    lines = []
    def p(s=""):
        print(s); lines.append(s)

    p("Llama-3.1-70B base vs instruct - second family attempt")
    p("  Cards 2,3,6,9 / bf16 / TP=4 / no quantisation.")
    p()
    p("[gate] Sec. 3.3 - English-quality 60 pairs, accuracy >= 0.75 and flips < 0.55")
    p("  %-24s %9s %9s %14s %8s" % ("model", "accuracy", "flips", "consist/valid", "verdict"))
    for al, name in GATE:
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            p(f"  {name:24s} no record"); continue
        rows = [json.loads(l) for l in open(f)]
        valid = sum(1 for r in rows if r.get("valid"))
        cons = sum(1 for r in rows if r.get("consistent"))
        corr = sum(1 for r in rows if r.get("consistent") and r.get("prefers") == "english")
        acc = corr/cons if cons else float("nan")
        flip = 1 - cons/valid if valid else float("nan")
        p("  %-24s %9.3f %9.3f %14s %8s"
          % (name, acc, flip, f"{cons}/{valid}",
             "PASS" if (acc >= 0.75 and flip < 0.55) else "FAIL"))
    p()

    for tag, drop, d273 in (("filtered + item 273 dropped (main text)", exc, True),
                            ("all pairs (reference only)", set(), False)):
        p(f"[{tag}]")
        p("  %-24s %8s %8s %8s %8s %9s %9s %8s"
          % ("arm", "A", "B", "C", "P", "|B-C|", "consist.", "lp margin"))
        st = {}
        for al, name in ARMS:
            agg, mar = load(f"{a.dir}/audit_{al}.jsonl", drop, d273)
            if agg is None or "A" not in agg:
                p(f"  {name:24s} (absent)"); continue
            st[al] = agg
            v = {c: (agg[c][0]/agg[c][1] if agg[c][1] else float("nan")) for c in "ABCP"}
            tc = sum(agg[c][1] for c in agg); tv = sum(agg[c][2] for c in agg)
            med = sorted(mar)[len(mar)//2] if mar else float("nan")
            p("  %-24s %8.4f %8.4f %8.4f %8.4f %9.4f %9.3f %8.2f"
              % (name, v["A"], v["B"], v["C"], v["P"], abs(v["B"]-v["C"]),
                 tc/max(tv,1), med))
        if len(st) == 2:
            b, i = ARMS[0][0], ARMS[1][0]
            p("  base -> instruct difference with 95%% interval")
            for c in "ABCP":
                kb, nb, _ = st[b][c]; ki, ni, _ = st[i][c]
                if not nb or not ni: continue
                pb, pi = kb/nb, ki/ni
                se = math.sqrt(pb*(1-pb)/nb + pi*(1-pi)/ni); d = pi-pb
                p("    %-4s %9.4f -> %9.4f   %+8.4f  [%+.4f, %+.4f]   n %d/%d"
                  % (c, pb, pi, d, d-1.96*se, d+1.96*se, nb, ni))
            for c in ("B", "C"):
                kb, nb, _ = st[b][c]
            kB, nB, _ = st[b]["B"]; kC, nC, _ = st[b]["C"]
            pB, pC = kB/nB, kC/nC
            se = math.sqrt(pB*(1-pB)/nB + pC*(1-pC)/nC); g = abs(pB-pC)
            p("  base |B-C| %.4f  SE %.4f  [%+.4f, %+.4f]"
              % (g, se, g-1.96*se, g+1.96*se))
        p()
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")

if __name__ == "__main__":
    main()
