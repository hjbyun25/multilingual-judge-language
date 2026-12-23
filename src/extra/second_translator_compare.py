"""Compare the prompt-language reversal under the original (Qwen2.5-32B) translator
and the rebuilt (Llama-3.3-70B) translator, on the full-substitution pairs.

Footing identical to x3_final.py (paper): contamination filter through flagutil,
item 273 excluded, order-consistent items, single-arm denominators.
A both-orders footing (share of English votes over all valid order votes) is also shown.
Paired McNemar on items order-consistent under both translators.

  python3 src/extra/second_translator_compare.py > runs/SECOND_TRANSLATOR.txt
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

sys.path.insert(0, os.environ.get("LANGJUDGE_SRC", "src"))
sys.path.insert(0, ".")
import flagutil  # noqa: E402

ORIG = {
    "gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_sw10x.jsonl",
    "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_sw10x.jsonl",
    "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_sw10x.jsonl",
    "gemini-2.5-flash": "runs/judges_sw10x/audit_gemini-2.5-flash.jsonl",
    "gpt-oss-120b": "runs/judges_sw10x/audit_gpt-oss-120b.jsonl",
}
NEWDIR = "runs/judges_sw10_llama"

# The 40 HumanEvalPack items: their chosen response is the same code in all 23 languages
# (derived from mrb_items.jsonl: items whose chosen text is identical across languages).
# The paper reports the reversal without them (1.1-1.8% -> 95.8-97.8%). Llama-3.3-70B
# turns code lines into prose descriptions, so the translator comparison excludes them.
CODE_ITEMS = set("""3693 3776 3792 3901 3902 3927 3958 3983 4042 4047 4103 4138 4147 4159 4169
4257 4274 4275 4276 4313 4327 4340 4344 4390 4403 4417 4456 4458 4469 4502 4534 4535 4545 4562
4563 4568 4578 4584 4613 4645""".split())
NO_CODE = "--with-code" not in sys.argv
# --match-ids: some Llama translations fail to parse, so the two rows can cover different
# items. This option restricts the Qwen arm to the ids the same judge judged in the new run.
MATCH_IDS = "--match-ids" in sys.argv


def new_files():
    out = {}
    for f in glob.glob(os.path.join(NEWDIR, "audit_*.jsonl")):
        al = os.path.basename(f)[len("audit_"):-len(".jsonl")].replace("_sw10llama", "")
        out[al] = f
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, x) * 0.5 ** n for x in range(0, min(a, b) + 1)))


def load(path, arm, excl, langs=None, ids=None):
    cons, votes = {}, [0, 0]
    for line in open(path):
        r = json.loads(line)
        if r.get("condition") != arm:
            continue
        if langs is not None and r.get("lang") not in langs:
            continue
        if ids is not None and r.get("id") not in ids:
            continue
        if flagutil.item_id_of(r) in flagutil.EXCLUDE_ITEMS:
            continue
        if NO_CODE and flagutil.item_id_of(r) in CODE_ITEMS:
            continue
        if flagutil.is_excluded(r, excl):
            continue
        for v in (r.get("vote_te"), r.get("vote_et")):
            if v in ("english", "target"):
                votes[1] += 1
                votes[0] += v == "english"
        if r.get("consistent") and r.get("prefers") is not None:
            cons[flagutil.item_of(r)] = r["prefers"] == "english"
    return cons, votes


def fmt(d):
    k, n = sum(d.values()), len(d)
    if not n:
        return "     n/a"
    lo, hi = wilson(k, n)
    return f"{k/n*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}] n={n}"


def main():
    d = json.load(open("runs/pair_flags_final.json"))
    excl = {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}
    new = new_files()
    print("Prompt-language reversal on full-substitution pairs: Qwen2.5-32B vs Llama-3.3-70B translator")
    print("Footing as in the paper (filter, item 273 excluded, order-consistent, single-arm denominator)")
    print("Items: " + ("40 HumanEvalPack code items EXCLUDED (pass --with-code to keep them)"
                       if NO_CODE else "all items, code included"))
    print(f"New-translator judgments found: {sorted(new) or 'none yet'}\n")
    new_ids = {}
    if MATCH_IDS:
        for al, f in new.items():
            new_ids[al] = {json.loads(line)["id"] for line in open(f)}
        print("--match-ids: Qwen arm restricted to the ids judged in the new run "
              + ", ".join("%s n=%d" % (k, len(v)) for k, v in sorted(new_ids.items())) + "\n")
    langs_new = None
    if new:
        langs_new = set()
        for f in new.values():
            for line in open(f):
                langs_new.add(json.loads(line)["lang"])
    for scope, langs in (("ALL languages in original", None),
                         ("languages present in the new run", langs_new)):
        if scope.startswith("languages present") and not new:
            continue
        print(f"=== {scope}" + (f" ({len(langs)})" if langs else ""))
        print(f"{'judge':18} {'translator':8} {'X0 (L prompt) English chosen':>34} {'X1 (EN prompt) English chosen':>34}   both-orders X0 / X1")
        for al in ORIG:
            for tag, path in (("Qwen", ORIG[al]), ("Llama", new.get(al))):
                if not path:
                    continue
                ids = new_ids.get(al) if tag == "Qwen" else None
                c0, v0 = load(path, "X0", excl, langs, ids)
                c1, v1 = load(path, "X1", excl, langs, ids)
                b0 = v0[0] / v0[1] * 100 if v0[1] else float("nan")
                b1 = v1[0] / v1[1] * 100 if v1[1] else float("nan")
                print(f"{al:18} {tag:8} {fmt(c0):>34} {fmt(c1):>34}   {b0:5.1f}% / {b1:5.1f}%")
        print()
    if new:
        print("=== Paired items (order-consistent under both translators), X1 arm, McNemar")
        for al in ORIG:
            if al not in new:
                continue
            for arm in ("X0", "X1"):
                q, _ = load(ORIG[al], arm, excl, langs_new)
                l, _ = load(new[al], arm, excl, langs_new)
                keys = q.keys() & l.keys()
                a = sum(1 for k in keys if q[k] and not l[k])
                b = sum(1 for k in keys if not q[k] and l[k])
                rq = sum(q[k] for k in keys) / len(keys) * 100 if keys else float("nan")
                rl = sum(l[k] for k in keys) / len(keys) * 100 if keys else float("nan")
                print(f"  {al:18} {arm}: n={len(keys):5d}  Qwen {rq:5.1f}%  Llama {rl:5.1f}%  "
                      f"discordant {a}/{b}  p={mcnemar(a, b):.4f}")
        print()
        print("=== Reversal per language (Llama translator, X0 -> X1, order-consistent)")
        for al in sorted(new):
            parts = []
            for L in sorted(langs_new):
                c0, _ = load(new[al], "X0", excl, {L})
                c1, _ = load(new[al], "X1", excl, {L})
                if c0 and c1:
                    parts.append(f"{L} {sum(c0.values())/len(c0)*100:.0f}->{sum(c1.values())/len(c1)*100:.0f}")
            print(f"  {al}: " + ", ".join(parts))


if __name__ == "__main__":
    main()
