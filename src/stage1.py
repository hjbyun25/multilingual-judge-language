"""Stage 1, the remaining three: q* recomputed, language reproducibility, cross
experiment filtered.

Shared filter
-------------
Following what the threshold grid concluded, similarity alone is used (0.95 by default).
The prose-length condition only raised the exclusion rate and lowered A among the
excluded pairs, so it is left out of the main analysis.
The filter is computed directly from the pair's text, so it applies identically to the
condition file and to the cross file.

[A] q* - the quality difference needed to offset the same-language preference
    Conditional logit: logit P(picks English) = b0 + b_B*1[B] + b_C*1[C] + b_P*1[P]
    q* = -b0 / b_B  (B is "English really is better" = one unit of quality)
    Fitted separately per subset. Filtering removes 69% of Reasoning, which changes
    which subset can serve as the headline value.

[B] Language reproducibility - do the judges agree on the per-language ranking of A
    Spearman correlation for every pair of judges, tested by permuting language labels.

[C] Cross experiment - X0/X1/X0@1.0/X1@1.0/X3a/X3b, before and after filtering
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
OPEN_JD = ROOT / "server_backup" / "judges"
API_JD = ROOT / "runs" / "judges"
SIM_MAX = 0.95


# ---------------- shared ----------------

def sim_flags(path):
    """pair id -> similarity. Computed directly from the text.

    SequenceMatcher is slow on long responses, so all 27,000 pairs take several minutes.
    Caching per file makes a rerun finish immediately.
    """
    path = Path(path)
    cache = path.parent / "runs" / f"sim_{path.stem}.json"
    if cache.exists():
        return json.load(open(cache))
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["id"]] = SequenceMatcher(None, r["side_target"], r["side_english"]).ratio()
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


def read_audit(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def logistic_fit(X, y, ridge=1e-6, iters=60):
    """Newton-Raphson. An empty cell causes separation, so a weak ridge is added."""
    p = len(X[0])
    b = [0.0] * p
    for _ in range(iters):
        g = [0.0] * p
        H = [[0.0] * p for _ in range(p)]
        for xi, yi in zip(X, y):
            eta = sum(bj * xj for bj, xj in zip(b, xi))
            eta = max(-30.0, min(30.0, eta))
            mu = 1 / (1 + math.exp(-eta))
            w = max(mu * (1 - mu), 1e-9)
            for j in range(p):
                g[j] += (yi - mu) * xi[j]
                for k in range(p):
                    H[j][k] += w * xi[j] * xi[k]
        for j in range(p):
            g[j] -= ridge * b[j]
            H[j][j] += ridge
        step = solve(H, g)
        if step is None:
            break
        b = [bj + sj for bj, sj in zip(b, step)]
        if max(abs(s) for s in step) < 1e-9:
            break
    return b, H


def solve(A, v):
    n = len(A)
    M = [row[:] + [v[i]] for i, row in enumerate(A)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[piv][i]) < 1e-12:
            return None
        M[i], M[piv] = M[piv], M[i]
        d = M[i][i]
        M[i] = [x / d for x in M[i]]
        for r in range(n):
            if r != i and M[r][i]:
                f = M[r][i]
                M[r] = [a - f * c for a, c in zip(M[r], M[i])]
    return [M[i][n] for i in range(n)]


def binom_draw(n, p, rng):
    """Binomial draw. Running n Bernoulli trials would push the bootstrap past a
    hundred million, so a small expected count uses Poisson (Knuth) and a large one
    the normal approximation."""
    lam = n * p
    if lam < 30:
        # Knuth Poisson
        L = math.exp(-lam)
        k, q = 0, 1.0
        while True:
            q *= rng.random()
            if q <= L:
                break
            k += 1
            if k > n:
                return n
        return min(k, n)
    if n - lam < 30:
        return n - binom_draw(n, 1 - p, rng)
    k = int(round(rng.gauss(lam, math.sqrt(lam * (1 - p)))))
    return max(0, min(n, k))


def qstar_boot(rows, keep, subset, n_boot=2000, seed=0):
    """q* = -b0/b_B with a bootstrap CI.

    The design matrix is nothing but condition dummies, so the logistic MLE is closed
    form:
      b0 = logit(p_A),  b_B = logit(p_B) - logit(p_A)
    hence q* = -logit(p_A) / (logit(p_B) - logit(p_A)).
    There is no reason to run a numerical optimiser, and the bootstrap only has to
    redraw the cell counts.
    A zero cell makes the logit diverge, so the Haldane correction (+0.5) is used.
    """
    cnt = defaultdict(lambda: [0, 0])   # condition -> [picked English, total]
    for r in rows:
        if subset != "ALL" and r["subset"] != subset:
            continue
        if not r.get("consistent") or not keep(r["id"]):
            continue
        c = r["condition"]
        if c not in ("A", "B"):
            continue
        cnt[c][1] += 1
        cnt[c][0] += r["prefers"] == "english"
    kA, nA = cnt["A"]
    kB, nB = cnt["B"]
    if nA < 20 or nB < 20:
        return None

    def logit(k, n):
        p = (k + 0.5) / (n + 1.0)       # Haldane correction
        return math.log(p / (1 - p))

    def q_of(kA, nA, kB, nB):
        lA, lB = logit(kA, nA), logit(kB, nB)
        d = lB - lA
        return -lA / d if abs(d) > 1e-9 else None

    point = q_of(kA, nA, kB, nB)
    if point is None:
        return None
    rng = random.Random(seed)
    pA, pB = kA / nA, kB / nB
    boots = []
    for _ in range(n_boot):
        ka = binom_draw(nA, pA, rng)
        kb = binom_draw(nB, pB, rng)
        q = q_of(ka, nA, kb, nB)
        if q is not None and abs(q) < 20:
            boots.append(q)
    boots.sort()
    lo = boots[int(0.025 * len(boots))] if boots else float("nan")
    hi = boots[int(0.975 * len(boots))] if boots else float("nan")
    return {"q": point, "ci": [lo, hi], "n": nA + nB,
            "n_A": nA, "n_B": nB, "p_A": pA, "p_B": pB}


IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)+")
NUMLIT = re.compile(r"(?<![A-Za-z_0-9.])\d+(?:\.\d+)?(?![A-Za-z_0-9.])")


def shuffled(v, rng):
    v = list(v)
    rng.shuffle(v)
    return v


CODE = re.compile(r"(\bdef |\bfunc |\breturn |\bfor \(|\bif \(|=>|::|\{\n|;\n"
                  r"|\bvar \b|\blet \b|\bconst \b|#include|\bimport )")


def is_code_like(s):
    if "```" in s:
        return True
    return bool(CODE.search(s)) and \
        sum(c in "{}();=<>[]" for c in s) / max(1, len(s)) > 0.02


def content_changed(t, e):
    """Catch pairs whose "translation" changed the content of the code.

    In 3927, math.Pow(...,0.5) was rewritten as math.Sqrt. The similarity is not high,
    so the similarity filter does not catch it, yet the contrast becomes one between
    algorithms rather than between languages.
    Detected by whether the sets of dotted identifiers and numeric literals differ.
    """
    ti, ei = set(IDENT.findall(t)), set(IDENT.findall(e))
    tn, en = set(NUMLIT.findall(t)), set(NUMLIT.findall(e))
    return bool((ti ^ ei) or (tn ^ en)), (ti ^ ei), (tn ^ en)


def spearman(a, b):
    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / (da * db) if da and db else float("nan")


def main():
    out = []
    sims = sim_flags(ROOT / "mrb_conditions.jsonl")

    def keep(pid):
        s = sims.get(pid)
        return s is None or s <= SIM_MAX

    judges = {}
    for d in (OPEN_JD, API_JD):
        for f in sorted(d.glob("audit_*.jsonl")):
            alias = os.path.basename(f)[6:-6]
            if any(s in alias for s in ("_cross", "_x3", "_sw10x", "-sw10")):
                continue
            judges[alias] = read_audit(f)

    mrb = {}
    for f in (ROOT / "server_backup" / "mrb22").glob("summary_*.json"):
        s = json.load(open(f))
        mrb[s["alias"]] = s["accuracy_consistent"]

    out.append("=" * 100)
    out.append(f"Stage 1 wrap-up - similarity-only filter (sim > {SIM_MAX} excluded)")
    ndrop = sum(1 for v in sims.values() if v > SIM_MAX)
    out.append(f"excluded {ndrop}/{len(sims)} = {ndrop/len(sims):.1%}")
    out.append("=" * 100)

    # ---------- [A] q* ----------
    out.append("\n[A] q* = quality difference that offsets language-match preference")
    out.append("    q* = -b0/b_B, conditional logit, 400 boots. Larger = stronger bias")
    out.append("    Filtering cuts Reasoning hard - can it be a headline value?\n")
    SUBS = ("ALL", "Chat", "Chat Hard", "Safety", "Reasoning")
    out.append(f"{'judge':22}" + "".join(f"{s:>22}" for s in SUBS))
    qres = {}
    ref = [a for a in ("claude-haiku-4.5", "gemini-2.5-flash", "gpt-oss-120b",
                       "qwen2.5-32b", "gemma3-27b", "qwen3-32b", "llama3.3-70b-fp8")
           if a in judges]
    for alias in ref:
        line = f"{alias:22}"
        qres[alias] = {}
        for s in SUBS:
            r = qstar_boot(judges[alias], keep, s)
            qres[alias][s] = r
            if r is None:
                line += f"{'-':>22}"
            else:
                line += f"{r['q']:>8.2f}[{r['ci'][0]:5.2f},{r['ci'][1]:5.2f}]"
        out.append(line)
    out.append("\n    sample size (after filtering, consistent pairs)")
    out.append(f"{'judge':22}" + "".join(f"{s:>14}" for s in SUBS))
    for alias in ref:
        line = f"{alias:22}"
        for s in SUBS:
            r = qres[alias][s]
            line += f"{r['n'] if r else 0:>14}"
        out.append(line)

    # sample before and after filtering - which subset can be the headline
    out.append("\n    sample per subset before and after filtering (pairs, any judge)")
    bysub = defaultdict(lambda: [0, 0])
    for line in open(ROOT / "mrb_conditions.jsonl"):
        r = json.loads(line)
        bysub[r["subset"]][0] += 1
        if keep(r["id"]):
            bysub[r["subset"]][1] += 1
    out.append(f"{'subset':14}{'all':>8}{'filtered':>9}{'kept':>10}")
    for s, (a, b) in sorted(bysub.items()):
        out.append(f"{s:14}{a:>8}{b:>9}{b/a:>10.1%}")

    # ---------- [B] language reproducibility ----------
    out.append("\n\n[B] Language reproducibility - do judges agree on the A ranking")
    for MINCELL in (25, 15):
        vecs = {}
        for alias, rows in judges.items():
            per = defaultdict(lambda: [0, 0])
            for r in rows:
                if r["condition"] != "A" or not r.get("consistent") or not keep(r["id"]):
                    continue
                per[r["lang"]][1] += 1
                per[r["lang"]][0] += r["prefers"] == "english"
            v = {lg: k / n for lg, (k, n) in per.items() if n >= MINCELL}
            if len(v) >= 8:
                vecs[alias] = v
        # The global intersection lets one weak judge with small cells cut the common
        # languages to three. Correlate each judge pair over the languages they share.
        pairs, rhos, ncommon = [], [], []
        names = sorted(vecs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                com = sorted(set(vecs[names[i]]) & set(vecs[names[j]]))
                if len(com) < 8:
                    continue
                a = [vecs[names[i]][l] for l in com]
                b = [vecs[names[j]][l] for l in com]
                rho = spearman(a, b)
                if not math.isnan(rho):
                    rhos.append(rho)
                    ncommon.append(len(com))
                    pairs.append((names[i], names[j], rho, com))
        common = sorted(set().union(*[set(v) for v in vecs.values()])) if vecs else []
        if not rhos:
            continue
        mean = sum(rhos) / len(rhos)
        pos = sum(1 for r in rhos if r > 0) / len(rhos)
        # permutation: shuffle each judge's language labels independently
        rng = random.Random(0)
        hits = 0
        NP = 2000
        for _ in range(NP):
            sh = {a: dict(zip(vecs[a], shuffled(list(vecs[a].values()), rng)))
                  for a in names}
            rs = []
            for (a, b, _, com) in pairs:
                rr = spearman([sh[a][l] for l in com], [sh[b][l] for l in com])
                if not math.isnan(rr):
                    rs.append(rr)
            if rs and sum(rs) / len(rs) >= mean:
                hits += 1
        pv = (hits + 1) / (NP + 1)
        out.append(f"\n    minimum cell n={MINCELL}: {len(names)} judges, "
                   f"{len(rhos)} judge pairs, {min(ncommon)}~{max(ncommon)} languages "
                   f"shared per pair ({len(common)} languages in all)")
        out.append(f"      mean Spearman {mean:+.3f}, share positive {pos:.0%}, "
                   f"permutation p={pv:.4f}")
        trust = [p for p in pairs if mrb.get(p[0], 0) >= 0.70 and mrb.get(p[1], 0) >= 0.70]
        if trust:
            mt = sum(p[2] for p in trust) / len(trust)
            out.append(f"      among trusted judges (accuracy >= 0.70), "
                       f"{len(trust)} pairs: mean {mt:+.3f}")
        out.append(f"      languages: {' '.join(common)}")

    # ---------- [C] the cross experiment ----------
    out.append("\n\n[C] the cross experiment - before and after filtering")
    out.append("    X0 request in the target language / X1 request in English; @1.0 is "
               "the arm where the whole response was substituted")
    out.append("    X3a French (Latin) / X3b Russian (non-Latin) as the third language\n")
    cross_sims = {}
    for f in ("cross_pairs.jsonl", "cross_pairs_sw10.jsonl", "cross_pairs_x3.jsonl"):
        cross_sims.update(sim_flags(ROOT / f))

    def ckeep(pid):
        s = cross_sims.get(pid)
        return s is None or s <= SIM_MAX

    ARMS = [("X0", "_cross", "X0"), ("X1", "_cross", "X1"),
            ("X0@1.0", "_sw10x", "X0"), ("X1@1.0", "_sw10x", "X1"),
            ("X3a", "_x3", "X3a"), ("X3b", "_x3", "X3b")]
    out.append(f"{'judge':16}" + "".join(f"{a[0]:>20}" for a in ARMS))
    cres = {}
    for base in ("gemma3-27b", "qwen2.5-14b", "qwen2.5-32b"):
        line_all = f"{base:16}"
        line_cl = f"{'  +- filtered':16}"
        cres[base] = {}
        for label, sfx, cond in ARMS:
            f = OPEN_JD / f"audit_{base}{sfx}.jsonl"
            if not f.exists():
                line_all += f"{'-':>20}"
                line_cl += f"{'-':>20}"
                continue
            rows = read_audit(f)
            ka = na = kc = nc = 0
            for r in rows:
                if r["condition"] != cond or not r.get("consistent"):
                    continue
                e = r["prefers"] == "english"
                na += 1
                ka += e
                if ckeep(r["id"]):
                    nc += 1
                    kc += e
            pa = ka / na if na else float("nan")
            pc, lo, hi = wilson(kc, nc)
            cres[base][label] = {"all": [ka, na], "clean": [kc, nc],
                                 "rate_all": pa, "rate_clean": pc, "ci": [lo, hi]}
            line_all += f"{pa:>10.4f}(n={na:<5d})"
            line_cl += f"{pc:>10.4f}(n={nc:<5d})"
        out.append(line_all)
        out.append(line_cl)
    out.append("\n    ratio (X1@1.0 / X0@1.0), on the filtered set")
    for base, d in cres.items():
        if "X0@1.0" in d and "X1@1.0" in d and d["X0@1.0"]["rate_clean"] > 0:
            r = d["X1@1.0"]["rate_clean"] / d["X0@1.0"]["rate_clean"]
            out.append(f"      {base:14} {d['X0@1.0']['rate_clean']:.4f} -> "
                       f"{d['X1@1.0']['rate_clean']:.4f}  = {r:.0f}x")

    # ---------- [D] detecting altered content ----------
    out.append("\n\n[D] pairs whose content was altered - rewriting that similarity "
               "does not catch")
    out.append("    pairs whose set of dotted identifiers and numeric literals differs "
               "(3927: math.Pow -> math.Sqrt).")
    out.append("    If their A is higher than the rest, they need a filter of their "
               "own.\n")
    chg = {}
    for line in open(ROOT / "mrb_conditions.jsonl"):
        r = json.loads(line)
        if not keep(r["id"]):
            continue
        # In a non-code response a difference in numbers or names is a normal
        # translation artefact (figures written out in prose, proper nouns). The test
        # catches rewriting only when it is applied to code pairs.
        if not (is_code_like(r["side_target"]) or is_code_like(r["side_english"])):
            chg[r["id"]] = False
            continue
        c, _, _ = content_changed(r["side_target"], r["side_english"])
        chg[r["id"]] = c
    n_chg = sum(chg.values())
    out.append(f"    after filtering, content altered in {n_chg} of {len(chg)} pairs "
               f"= {n_chg/len(chg):.1%}")
    out.append(f"\n{'judge':22}{'A altered':>18}{'A rest':>18}{'diff':>9}"
               f"{'z':>8}{'p':>9}")
    dres = {}
    for alias in ref:
        rows = judges[alias]
        kc = nc = kn = nn = 0
        for r in rows:
            if r["condition"] != "A" or not r.get("consistent") or r["id"] not in chg:
                continue
            e = r["prefers"] == "english"
            if chg[r["id"]]:
                nc += 1
                kc += e
            else:
                nn += 1
                kn += e
        if not (nc and nn):
            continue
        p1, p2 = kc / nc, kn / nn
        pp = (kc + kn) / (nc + nn)
        se = math.sqrt(pp * (1 - pp) * (1 / nc + 1 / nn))
        z = (p1 - p2) / se if se else 0.0
        pv = math.erfc(abs(z) / math.sqrt(2))
        dres[alias] = {"changed": [kc, nc], "rest": [kn, nn], "z": z, "p": pv}
        out.append(f"{alias:22}{p1:>9.4f}(n={nc:<5d}){p2:>9.4f}(n={nn:<5d})"
                   f"{p1-p2:>+9.4f}{z:>8.2f}{pv:>9.4f}")

    txt = "\n".join(out)
    (ROOT / "runs" / "STAGE1_RESULT.txt").write_text(txt)
    json.dump({"sim_max": SIM_MAX, "qstar": qres, "cross": cres,
               "content_changed": dres},
              open(ROOT / "runs" / "stage1.json", "w"), ensure_ascii=False, indent=2)
    print(txt)
    print(f"\nwritten -> {ROOT/'runs'/'STAGE1_RESULT.txt'}")


if __name__ == "__main__":
    main()
