"""Language-level covariates of the condition-A rate (Appendix F.3), final filter and item 273 excluded.

Method
  - Condition-A English selections pooled over the 14 selected judges per language, Haldane log-odds
  - inverse-variance weighted regression, permutation test that reshuffles the covariate across
    languages (the language is the sampling unit)
  - script and resource tier use the fixed classifications below
A judge fixed-effects version (each judge's log-odds centred on its own mean, then the same
permutation) is reported with it, to check that pooling did not make the result.

Items
  [1] script (Latin against non-Latin)
  [2] resource tier (1 to 5)
  [3] Latin-character share of the target-language response, within the non-Latin languages
  [4] orthography (Simplified zh against Traditional zho_Hant), all items and item-matched

Usage: python src/lang_covariates.py   (run from the release root, next to runs/)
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcpair import filter_pairs  # noqa: E402

# Fixed classifications. zho_Hant takes the same resource tier as zh.
SCRIPT = {"zh": "han", "zho_Hant": "han_hant", "hi": "devanagari", "cs": "latin", "ko": "hangul",
          "id": "latin", "ro": "latin", "it": "latin", "fa": "arabic", "he": "hebrew",
          "tr": "latin", "pt": "latin", "uk": "cyrillic", "pl": "latin", "vi": "latin",
          "fr": "latin", "ja": "han_kana", "de": "latin", "nl": "latin", "ar": "arabic",
          "el": "greek", "ru": "cyrillic", "es": "latin"}
RES = {"zh": 5, "zho_Hant": 5, "hi": 3, "cs": 3, "ko": 4, "id": 3, "ro": 3, "it": 4, "fa": 3,
       "he": 3, "tr": 4, "pt": 4, "uk": 3, "pl": 4, "vi": 3, "fr": 5, "ja": 5, "de": 5,
       "nl": 4, "ar": 4, "el": 3, "ru": 4, "es": 5}


def haldane(k, n):
    p = (k + .5) / (n + 1)
    return math.log(p / (1 - p)), 1 / (k + .5) + 1 / (n - k + .5)


def wls(x, y, w):
    sw = sum(w)
    mx = sum(wi * xi for wi, xi in zip(w, x)) / sw
    my = sum(wi * yi for wi, yi in zip(w, y)) / sw
    sxx = sum(wi * (xi - mx) ** 2 for wi, xi in zip(w, x))
    if sxx == 0:
        return float("nan"), float("nan")
    b = sum(wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, x, y)) / sxx
    a = my - b * mx
    ssr = sum(wi * (yi - a - b * xi) ** 2 for wi, xi, yi in zip(w, x, y))
    sst = sum(wi * (yi - my) ** 2 for wi, yi in zip(w, y))
    return b, (1 - ssr / sst) if sst else float("nan")


def perm_p(x, y, w, n=20000, seed=0):
    b0, _ = wls(x, y, w)
    g = random.Random(seed)
    xs = list(x)
    hits = 0
    for _ in range(n):
        g.shuffle(xs)
        b, _ = wls(xs, y, w)
        hits += abs(b) >= abs(b0)
    return (hits + 1) / (n + 1)


def main():
    pairs = [json.loads(l) for l in open(ROOT / "runs" / "mrb_conditions.jsonl")]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])
    meta = {p["id"]: p for p in pairs}

    acc = {}
    for d in ("runs/mrb22",):
        for f in (ROOT / d).glob("summary_*.json"):
            s = json.load(open(f))
            acc[s["alias"]] = s["accuracy_consistent"]
    THINK_X = {"r1-distill-32b": "r1-distill-32b-th", "bllossom-qwen-32b": "bllossom-qwen-32b-th",
               "r1-distill-llama-8b": "r1-distill-llama-8b-th", "bllossom-llama-8b": "bllossom-llama-8b-th"}

    judges = {}
    for d in ("runs/judges",):
        for f in sorted((ROOT / d).glob("audit_*.jsonl")):
            al = os.path.basename(f)[6:-6]
            if any(s in al for s in ("_cross", "_x3", "_sw10x", "-sw10", "-s0", "-s1")):
                continue
            if al == "bllossom-llama-8b":          # 64.7% of condition A unparsed, excluded earlier
                continue
            x = acc.get(THINK_X.get(al, al))
            if x is None or x < 0.75:                 # selected judges (accuracy 0.75 and above)
                if not al.startswith(("claude", "gemini", "gpt-oss")):
                    continue
            judges[al] = [r for r in (json.loads(l) for l in open(f))
                          if not (r["id"].split("_")[-2] == "273")]
    out = [f"{len(judges)} judges (M-RewardBench accuracy 0.75 and above, plus the API judges): {', '.join(sorted(judges))}",
           f"final filter removes {len(drop)} pairs"]

    # judge x language condition-A cells
    cell = defaultdict(lambda: [0, 0])
    for al, rows in judges.items():
        for r in rows:
            if r["condition"] != "A" or r["id"] in drop or not r.get("consistent"):
                continue
            c = cell[(al, r["lang"])]
            c[1] += 1
            c[0] += r["prefers"] == "english"
    langs = sorted({l for _, l in cell})

    # pooled version
    pool = defaultdict(lambda: [0, 0])
    for (al, l), (k, n) in cell.items():
        pool[l][0] += k
        pool[l][1] += n
    lo, va = {}, {}
    for l in langs:
        lo[l], va[l] = haldane(*pool[l])

    # judge fixed-effects version: each judge's log-odds centred on its own mean, then weighted by language
    fe = {}
    for l in langs:
        num = den = 0.0
        for al in judges:
            ls = [lg for lg in langs if cell[(al, lg)][1] >= 20]
            if l not in ls:
                continue
            vals = {lg: haldane(*cell[(al, lg)]) for lg in ls}
            mean = sum(v[0] for v in vals.values()) / len(vals)
            y, v = vals[l]
            num += (y - mean) / v
            den += 1 / v
        fe[l] = (num / den, 1 / den) if den else (float("nan"), float("nan"))

    out.append("\nCondition A per language (pooled)")
    out.append(f"{'lang':10}{'script':12}{'res':>4}{'k/n':>12}{'rate':>9}{'logodds':>9}")
    for l in sorted(langs, key=lambda l: -lo[l]):
        k, n = pool[l]
        out.append(f"{l:10}{SCRIPT[l]:12}{RES[l]:>4}{f'{k}/{n}':>12}{k/n:>9.4f}{lo[l]:>9.2f}")

    def regress(label, xs_of, lang_set):
        L = [l for l in lang_set if xs_of(l) is not None]
        x = [xs_of(l) for l in L]
        for name, src in (("pooled", {l: (lo[l], va[l]) for l in L}), ("judge FE", fe)):
            y = [src[l][0] for l in L]
            w = [1 / src[l][1] for l in L]
            b, r2 = wls(x, y, w)
            p = perm_p(x, y, w)
            out.append(f"  {label:34} [{name:8}] languages {len(L):2}  beta {b:+.3f}  R2 {r2:.3f}  perm p {p:.3f}")
        return

    out.append("\n[1] script (is_latin)")
    for lset, tag in ((langs, "23 languages"), ([l for l in langs if l != "zho_Hant"], "22 (without Traditional Chinese)"),
                      ([l for l in langs if l not in ("zh", "zho_Hant")], "21 (without both Chinese)")):
        regress(tag, lambda l: 1.0 if SCRIPT[l] == "latin" else 0.0, lset)
    out.append("\n[2] resource tier (1 to 5)")
    for lset, tag in ((langs, "23 languages"), ([l for l in langs if l != "zho_Hant"], "22")):
        regress(tag, lambda l: float(RES[l]), lset)

    # [3] Latin-character share within the non-Latin languages
    lat = defaultdict(lambda: [0, 0])
    for p in pairs:
        if p["condition"] != "A" or p["id"] in drop:
            continue
        t = p["side_target"]
        letters = [ch for ch in t if ch.isalpha()]
        lat[p["lang"]][0] += sum(1 for ch in letters if "a" <= ch.lower() <= "z")
        lat[p["lang"]][1] += len(letters)
    ratio = {l: lat[l][0] / lat[l][1] for l in langs if lat[l][1]}
    nonlat = [l for l in langs if SCRIPT[l] != "latin"]
    out.append("\n[3] Latin-character share, within the non-Latin languages (Latin letters / all letters in the target-language response)")
    out.append("     " + ", ".join(f"{l} {ratio[l]:.3f}" for l in sorted(nonlat, key=lambda l: -ratio[l])))
    regress("non-Latin languages", lambda l: ratio[l], nonlat)
    regress("non-Latin, without Traditional Chinese", lambda l: ratio[l], [l for l in nonlat if l != "zho_Hant"])
    regress("non-Latin, without both Chinese", lambda l: ratio[l], [l for l in nonlat if l not in ("zho_Hant", "zh")])

    # [4] Simplified against Traditional
    out.append("\n[4] orthography, Simplified (zh) against Traditional (zho_Hant)")
    def item(pid):
        return meta[pid]["item_id"]
    k1 = n1 = k2 = n2 = 0
    per_judge = []
    disc_z = disc_h = 0                            # item-matched discordant pairs (zh only / zho_Hant only)
    for al, rows in judges.items():
        zh, zt = {}, {}
        for r in rows:
            if r["condition"] != "A" or r["id"] in drop or not r.get("consistent"):
                continue
            e = r["prefers"] == "english"
            if r["lang"] == "zh":
                zh[item(r["id"])] = e
            elif r["lang"] == "zho_Hant":
                zt[item(r["id"])] = e
        k1 += sum(zh.values()); n1 += len(zh); k2 += sum(zt.values()); n2 += len(zt)
        common = set(zh) & set(zt)
        a = sum(zh[i] for i in common); b = sum(zt[i] for i in common)
        disc_z += sum(1 for i in common if zh[i] and not zt[i])
        disc_h += sum(1 for i in common if zt[i] and not zh[i])
        if common:
            per_judge.append((al, len(common), a / len(common), b / len(common)))
    # all items: two-proportion z
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    out.append(f"  all items   Simplified {p1:.4f} ({k1}/{n1})  Traditional {p2:.4f} ({k2}/{n2})  "
               f"z {z:+.2f}  p {math.erfc(abs(z)/math.sqrt(2)):.3f}")
    # item-matched: exact McNemar on the discordant pairs
    m = disc_z + disc_h
    from math import comb
    tail = sum(comb(m, i) for i in range(0, min(disc_z, disc_h) + 1)) / 2 ** m if m else 1.0
    p_mc = min(1.0, 2 * tail)
    out.append(f"  item-matched   discordant pairs {m}: Simplified only {disc_z}, Traditional only {disc_h}  "
               f"exact McNemar p {p_mc:.3f}")
    # per-judge sign permutation
    diffs = [b - a for _, _, a, b in per_judge]
    md = sum(diffs) / len(diffs)
    g = random.Random(0)
    hits = sum(1 for _ in range(20000)
               if abs(sum(d * g.choice((-1, 1)) for d in diffs) / len(diffs)) >= abs(md))
    out.append(f"  per-judge item-matched difference (Traditional minus Simplified) mean {md:+.4f}, Traditional higher in "
               f"{sum(1 for d in diffs if d > 0)}/{len(diffs)} judges, sign permutation p {(hits+1)/20001:.3f}")

    txt = "\n".join(out)
    (ROOT / "runs" / "LANG_COVARIATES.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
