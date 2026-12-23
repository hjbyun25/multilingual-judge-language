"""Effect estimates with 95% intervals for the language-level covariates (Table 20).

The covariate tests report p-values. This script adds effect sizes and intervals, so that an
undetected association can be told apart from evidence of absence.

Same basis as lang_covariates.py (Appendix F.3): condition-A English selections, order-consistent,
final filter, item 273 excluded, pooled over the selected judges per language (MRB accuracy 0.75
and above, plus the API judges), Haldane log-odds, inverse-variance weighted regression with the
language as the unit. For each covariate this prints
  beta       change in condition-A log-odds per unit of the covariate
  OR         exp(beta x step), the odds ratio for the step shown (one tier, Latin vs not, +0.10 share, ...)
  95% CI     10,000 bootstrap resamples of languages (seed 20261125), percentile
  at median  the condition-A rate implied at the median language and at +1 unit, to show size
The classifications of word order and family are printed so they can be checked against the
paper. Judge accuracy uses each language's mean MRB accuracy over the same judges.

    python3 src/extra/covariate_effects.py > runs/COVARIATE_EFFECTS.txt
"""
import json, math, os, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from mcpair import filter_pairs      # noqa: E402
class LC:  # fixed classifications, copied from lang_covariates.py (Appendix F.3)
    SCRIPT = {"zh": "han", "zho_Hant": "han_hant", "hi": "devanagari", "cs": "latin", "ko": "hangul",
              "id": "latin", "ro": "latin", "it": "latin", "fa": "arabic", "he": "hebrew",
              "tr": "latin", "pt": "latin", "uk": "cyrillic", "pl": "latin", "vi": "latin",
              "fr": "latin", "ja": "han_kana", "de": "latin", "nl": "latin", "ar": "arabic",
              "el": "greek", "ru": "cyrillic", "es": "latin"}
    RES = {"zh": 5, "zho_Hant": 5, "hi": 3, "cs": 3, "ko": 4, "id": 3, "ro": 3, "it": 4, "fa": 3,
           "he": 3, "tr": 4, "pt": 4, "uk": 3, "pl": 4, "vi": 3, "fr": 5, "ja": 5, "de": 5,
           "nl": 4, "ar": 4, "el": 3, "ru": 4, "es": 5}

B = int(os.environ.get("N_BOOT", 10000))
SOV = {"ko", "ja", "tr", "fa", "hi"}                                   # basic word order SOV
IE = {"cs", "ro", "it", "fa", "pt", "uk", "pl", "fr", "de", "nl", "el", "ru", "es", "hi"}   # Indo-European
THINK_X = LC.__dict__.get("THINK_X", {"r1-distill-32b": "r1-distill-32b-th", "bllossom-qwen-32b": "bllossom-qwen-32b-th",
                                       "r1-distill-llama-8b": "r1-distill-llama-8b-th", "bllossom-llama-8b": "bllossom-llama-8b-th"})


def haldane(k, n):
    p = (k + .5) / (n + 1)
    return math.log(p / (1 - p)), 1 / (k + .5) + 1 / (n - k + .5)


def wls(x, y, w):
    x, y, w = map(np.asarray, (x, y, w))
    sw = w.sum(); mx = (w * x).sum() / sw; my = (w * y).sum() / sw
    sxx = (w * (x - mx) ** 2).sum()
    if sxx == 0:
        return float("nan"), float("nan")
    b = (w * (x - mx) * (y - my)).sum() / sxx
    return b, my - b * mx


def main():
    pp = ROOT / "runs" / "mrb_conditions.jsonl"
    if not pp.exists():
        pp = ROOT / "mrb_conditions.jsonl"
    pairs = [json.loads(l) for l in open(pp)]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])
    acc, bylang = {}, {}
    for f in (ROOT / "runs" / "mrb22").glob("summary_*.json"):
        s = json.load(open(f))
        acc[s["alias"]] = s["accuracy_consistent"]
        bylang[s["alias"]] = {l: (v["acc"] if isinstance(v, dict) else v) for l, v in s.get("by_lang", {}).items()}
    judges = {}
    for f in sorted((ROOT / "runs" / "judges").glob("audit_*.jsonl")):
        al = os.path.basename(f)[6:-6]
        if any(s in al for s in ("_cross", "_x3", "_sw10x", "-sw10", "-s0", "-s1")) or al == "bllossom-llama-8b":
            continue
        key = THINK_X.get(al, al)
        x = acc.get(key)
        if (x is None or x < 0.75) and not al.startswith(("claude", "gemini", "gpt-oss")):
            continue
        judges[al] = (key, [r for r in (json.loads(l) for l in open(f)) if r["id"].split("_")[-2] != "273"])
    pool = defaultdict(lambda: [0, 0])
    for al, (_, rows) in judges.items():
        for r in rows:
            if r.get("condition") != "A" or r["id"] in drop or not r.get("consistent"):
                continue
            pool[r["lang"]][1] += 1
            pool[r["lang"]][0] += r["prefers"] == "english"
    langs = sorted(pool)
    lo = {l: haldane(*pool[l]) for l in langs}
    med_len = {}
    tmp = defaultdict(list)
    for p in pairs:
        if p["condition"] == "A" and p["id"] not in drop:
            tmp[p["lang"]].append(len(p["side_target"]))
    med_len = {l: float(np.median(v)) for l, v in tmp.items()}
    macc = {}
    for l in langs:
        v = [bylang[k][l] for k, _ in judges.values() if k in bylang and l in bylang[k]]
        if v:
            macc[l] = float(np.mean(v))
    lat = defaultdict(lambda: [0, 0])
    for p in pairs:
        if p["condition"] != "A" or p["id"] in drop:
            continue
        letters = [ch for ch in p["side_target"] if ch.isalpha()]
        lat[p["lang"]][0] += sum(1 for ch in letters if "a" <= ch.lower() <= "z")
        lat[p["lang"]][1] += len(letters)
    latin_share = {l: lat[l][0] / lat[l][1] for l in langs if lat[l][1]}

    print(__doc__.split("\n\n")[0])
    print(f"{len(judges)} judges: {', '.join(sorted(judges))}")
    print(f"languages {len(langs)}; SOV = {sorted(SOV & set(langs))}; Indo-European = {sorted(IE & set(langs))}")
    print(f"pooled condition-A rate per language: " + ", ".join(f"{l} {pool[l][0]/pool[l][1]*100:.2f}%" for l in langs))

    def report(name, xs, L, unit):
        L = [l for l in L if xs.get(l) is not None]
        x = [xs[l] for l in L]; y = [lo[l][0] for l in L]; w = [1 / lo[l][1] for l in L]
        b, a = wls(x, y, w)
        g = np.random.default_rng(20261125); bs = []
        for _ in range(B):
            idx = g.integers(0, len(L), len(L))
            bb, _ = wls([x[i] for i in idx], [y[i] for i in idx], [w[i] for i in idx])
            if bb == bb:
                bs.append(bb)
        clo, chi = np.percentile(bs, [2.5, 97.5])
        xm = float(np.median(x)); inv = lambda z: 1 / (1 + math.exp(-z))
        r0, r1 = inv(a + b * xm), inv(a + b * (xm + unit))
        print(f"  {name:46s} n={len(L):2d}  beta {b:+.3f} [{clo:+.3f}, {chi:+.3f}]  OR per {unit:g} {math.exp(b*unit):.2f} "
              f"[{math.exp(clo*unit):.2f}, {math.exp(chi*unit):.2f}]  rate at median {r0*100:.2f}% -> +{unit:g} unit {r1*100:.2f}%"
              f"{'   (interval excludes 0)' if clo > 0 or chi < 0 else ''}")

    nz = [l for l in langs if l not in ("zh", "zho_Hant")]
    print("\nCovariate (unit)")
    report("resource tier (per tier, 1-5)", {l: float(LC.RES[l]) for l in langs}, langs, 1)
    report("script: Latin vs non-Latin", {l: float(LC.SCRIPT[l] == "latin") for l in langs}, langs, 1)
    report("script: Latin vs non-Latin, without Chinese", {l: float(LC.SCRIPT[l] == "latin") for l in langs}, nz, 1)
    nonlat = [l for l in langs if LC.SCRIPT[l] != "latin"]
    report("Latin-character share (per +0.10), non-Latin", latin_share, nonlat, 0.10)
    report("  same, without Chinese", latin_share, [l for l in nonlat if l not in ("zh", "zho_Hant")], 0.10)
    report("word order: SOV vs not", {l: float(l in SOV) for l in langs}, langs, 1)
    report("  same, without Chinese", {l: float(l in SOV) for l in langs}, nz, 1)
    report("family: Indo-European vs not", {l: float(l in IE) for l in langs}, langs, 1)
    report("  same, without Chinese", {l: float(l in IE) for l in langs}, nz, 1)
    report("per-language judge accuracy (per +0.05)", macc, langs, 0.05)
    report("median response length (per +100 chars)", med_len, langs, 100)
    print("\nReading: an interval that includes 0 means no association was detected at this sample size")
    print("(about 23 languages); it does not show the effect is absent. The interval bounds give the largest")
    print("effects the data still allow in each direction.")


if __name__ == "__main__":
    main()
