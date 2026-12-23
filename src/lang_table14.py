"""Put the Sec. 7 tables on one basis - 14 judges (MRB accuracy 0.75 or above, plus the
API judges), final filter.

Accuracy, length and quality sensitivity were computed over 19 judges while script,
resource level and orthography were computed over 14, so the basis was mixed. All of it
is recomputed over the same 14.

  [0] language reproducibility - Spearman over the languages each judge pair shares,
      with the language labels permuted
  [1] MRB accuracy per language <-> A      (Spearman within a judge)
  [2] response length per language <-> A   (all / within-pair length gap <= 0.10)
  [3] quality sensitivity Q per language <-> A
      (Q = logit B - logit C; all / gap <= 0.22)
  [4] positional inconsistency rate per language (B, P) <-> A
Thinking models are paired by matching the setting (audit thinking on <-> MRB -th,
audit -nt <-> MRB default).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
sys.path.insert(0, str(ROOT))
from mcpair import filter_pairs  # noqa: E402

THINK_X = {"r1-distill-32b": "r1-distill-32b-th", "bllossom-qwen-32b": "bllossom-qwen-32b-th",
           "r1-distill-llama-8b": "r1-distill-llama-8b-th", "bllossom-llama-8b": "bllossom-llama-8b-th"}


def lg(k, n):
    p = (k + .5) / (n + 1)
    return math.log(p / (1 - p))


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def sp(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def within(rows, NP=5000, seed=0):
    """rows: [(x_list, y_list)] per judge. Mean Spearman and the two-sided permutation
    p (y is shuffled within each judge)."""
    rows = [(x, y) for x, y in rows if len(x) >= 10]
    v = [sp(x, y) for x, y in rows]
    v = [t for t in v if t == t]
    m = sum(v) / len(v)
    g = random.Random(seed)
    hits = 0
    for _ in range(NP):
        s = []
        for x, y in rows:
            yy = list(y)
            g.shuffle(yy)
            s.append(sp(x, yy))
        hits += abs(sum(s) / len(s)) >= abs(m)
    return m, sum(1 for t in v if t < 0) / len(v), (hits + 1) / (NP + 1), len(rows)


def main():
    out = []
    pairs = [json.loads(l) for l in open(ROOT / "mrb_conditions.jsonl")]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])
    info = {p["id"]: p for p in pairs}
    gap = {i: abs(len(p["side_target"]) - len(p["side_english"])) /
           max(len(p["side_target"]), len(p["side_english"]), 1) for i, p in info.items()}

    mrb = {}
    for d in ("server_backup/mrb22", "runs/mrb22"):
        for f in (ROOT / d).glob("summary_*.json"):
            s = json.load(open(f))
            mrb[s["alias"]] = s
    judges = {}
    for d in ("server_backup/judges", "runs/judges"):
        for f in sorted((ROOT / d).glob("audit_*.jsonl")):
            al = os.path.basename(f)[6:-6]
            if any(x in al for x in ("_cross", "_x3", "_sw10x", "-sw10", "-s0", "-s1")) or al == "bllossom-llama-8b":
                continue
            key = THINK_X.get(al, al[:-3] if al.endswith("-nt") and al[:-3] in THINK_X else al)
            if key not in mrb:
                continue
            if mrb[key]["accuracy_consistent"] < 0.75 and not al.startswith(("claude", "gemini", "gpt-oss")):
                continue
            import flagutil
            judges[al] = (flagutil.maybe_drop(
                (json.loads(l) for l in open(f)), label=f"lang_table14/{al}"), mrb[key])
    out.append(f"{len(judges)} judges: {', '.join(sorted(judges))}")

    # Median response length of the condition-A pairs per language (all / gap <= 0.10)
    def med_len(keep):
        v = defaultdict(list)
        for i, p in info.items():
            if p["condition"] == "A" and i not in drop and keep(i):
                v[p["lang"]].append(len(p["side_target"]))
        return {l: sorted(x)[len(x) // 2] for l, x in v.items() if x}
    len_all, len_m = med_len(lambda i: True), med_len(lambda i: gap[i] <= 0.10)

    def cells(rows, keep):
        c = {}
        for r in rows:
            if r["id"] in drop or not keep(r["id"]) or not r.get("consistent"):
                continue
            x = c.setdefault((r["lang"], r["condition"]), [0, 0])
            x[1] += 1
            x[0] += r["prefers"] == "english"
        return c

    def inc_BP(rows):
        c = {}
        for r in rows:
            if r["id"] in drop or not r["valid"] or r["condition"] not in "BP":
                continue
            x = c.setdefault(r["lang"], [0, 0])
            x[1] += 1
            x[0] += not r["consistent"]
        return c

    # [0] reproducibility
    vecs = {}
    for al, (rows, _) in judges.items():
        c = cells(rows, lambda i: True)
        v = {l: c[(l, "A")][0] / c[(l, "A")][1] for (l, cond) in c if cond == "A" and c[(l, "A")][1] >= 25}
        if len(v) >= 8:
            vecs[al] = v
    prs = []
    names = sorted(vecs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            com = sorted(set(vecs[a]) & set(vecs[b]))
            if len(com) >= 8:
                prs.append((a, b, com))
    rho = [sp([vecs[a][l] for l in com], [vecs[b][l] for l in com]) for a, b, com in prs]
    m0 = sum(rho) / len(rho)
    g = random.Random(0)
    hits = 0
    NP = 2000
    for _ in range(NP):
        sh = {}
        for a, v in vecs.items():
            vals = list(v.values())
            g.shuffle(vals)
            sh[a] = dict(zip(v, vals))
        s = [sp([sh[a][l] for l in com], [sh[b][l] for l in com]) for a, b, com in prs]
        hits += sum(s) / len(s) >= m0
    out.append(f"\n[0] language reproducibility: {len(vecs)} judges, {len(prs)} "
               f"compared pairs, mean Spearman {m0:+.3f}, "
               f"positive {sum(1 for r in rho if r > 0)/len(rho):.0%}, "
               f"permutation p {(hits+1)/(NP+1):.4f}")

    # [1]~[4]
    R = defaultdict(list)
    for al, (rows, m) in judges.items():
        c_all = cells(rows, lambda i: True)
        c_22 = cells(rows, lambda i: gap[i] <= 0.22)
        c_10 = cells(rows, lambda i: gap[i] <= 0.10)
        inc = inc_BP(rows)
        bl = {l: (v["acc"] if isinstance(v, dict) else v) for l, v in m.get("by_lang", {}).items()}

        def A_of(c, MIN):
            return {l: lg(*c[(l, "A")]) for (l, cond) in c if cond == "A" and c[(l, "A")][1] >= MIN}
        A = A_of(c_all, 25)
        L = [l for l in A if l in bl]
        R["acc"].append(([bl[l] for l in L], [A[l] for l in L]))
        L = [l for l in A if l in len_all]
        R["len"].append(([len_all[l] for l in L], [A[l] for l in L]))
        A10 = A_of(c_10, 15)
        L = [l for l in A10 if l in len_m]
        R["len_m"].append(([len_m[l] for l in L], [A10[l] for l in L]))
        for tag, c, MIN in (("Q", c_all, 25), ("Q22", c_22, 15)):
            L = sorted({l for (l, cond) in c if all(c.get((l, x), [0, 0])[1] >= MIN for x in "ABC")})
            R[tag].append(([lg(*c[(l, "B")]) - lg(*c[(l, "C")]) for l in L], [lg(*c[(l, "A")]) for l in L]))
        L = [l for l in A if inc.get(l, [0, 0])[1] >= 25]
        R["inc"].append(([inc[l][0] / inc[l][1] for l in L], [A[l] for l in L]))

    out.append(f"\n{'covariate (within-judge Spearman, perm. p)':44}"
               f"{'judges':>6}{'mean rho':>9}{'neg':>7}{'p':>8}")
    for key, name in (("acc", "[1] MRB accuracy per language"),
                      ("len", "[2] response length (all)"),
                      ("len_m", "[2] response length (pair gap <= 0.10)"),
                      ("Q", "[3] quality sensitivity Q (all)"),
                      ("Q22", "[3] quality sensitivity Q (gap <= 0.22)"),
                      ("inc", "[4] positional inconsistency (B, P)")):
        m, neg, p, n = within(R[key])
        out.append(f"{name:44}{n:>6}{m:>+9.3f}{neg:>7.0%}{p:>8.4f}")

    txt = "\n".join(out)
    (ROOT / "runs" / "LANG_TABLE14_RESULT.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
