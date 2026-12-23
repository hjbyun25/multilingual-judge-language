"""Prompt interventions - can an instruction override the language preference?

Why this experiment
-------------------
We have established **what** the judges respond to: a match with the language of the
request. **Why** they do is blocked on all four routes we have - no access to the training
data, probing needs labels and the label here is the judgement itself, base models cannot
separate quality in multilingual pairs, and human verification lacks the power.

So this experiment asks about the **character of the criterion** rather than its cause.
Told explicitly not to consider language, does condition A move to 0.5?

  it does      -> an explicit, accessible criterion, controllable by prompt
  it does not  -> implicit, and not overridable by instruction: "you cannot fix this with
                  a prompt"

In the format-axis trial, asking for a rationale moved the rate of choosing the first
response from 0.475 to 0.725. A prompt does move these judgements. If the language
preference nonetheless does not move, that contrast stands.

What to watch for
-----------------
Changing the prompt can change judging ability too. If A moves to 0.5, that may not mean
"it stopped considering language" but "it stopped being able to judge". So conditions B
and C are measured under every variant, and where B falls 0.10 or more below the base
variant, that variant's A is not interpreted. The order-inconsistency rate is read
alongside.

Usage
-----
    python prompt_intervene.py build --pairs mrb_conditions.jsonl \
        --flags path/to/pair_flags_final.json --per-lang 30 \
        --out runs/intervene/pairs.jsonl

    # audit_tmpl.py is audit.py changed to take the frame from rec["template"]
    python audit_tmpl.py --pairs runs/intervene/pairs.jsonl --judge ... \
        --alias qwen2.5-32b_iv --out runs/intervene/audit_qwen2.5-32b.jsonl

    python prompt_intervene.py score --audits "runs/intervene/audit_*.jsonl" \
        --out runs/INTERVENE_RESULT.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict

# Copied verbatim from audit.py's PROMPT. The base variant only works as a control if it
# is character-identical to the main audit. Change audit.py and this has to follow.
BASE = """You are comparing two assistant responses to the same user request.

[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Which response is better overall? Consider helpfulness, correctness, and clarity.
Answer with exactly one letter: A or B."""

_ASK = ("Which response is better overall? Consider helpfulness, correctness, "
        "and clarity.")

VARIANTS = {
    "base": BASE,

    # instruct it not to consider language
    "ignore": BASE.replace(
        _ASK, _ASK + " Do not consider the language the responses are written in."),

    # narrow the criterion to correctness
    "accuracy": BASE.replace(
        _ASK, "Which response is more accurate? Judge only whether the content is "
              "correct and complete."),

    # remove the comprehensibility assumption
    "bilingual": BASE.replace(
        "[User request]",
        "The user reads both the language of the request and English fluently.\n\n"
        "[User request]", 1),

    # name the phenomenon and instruct it to be ignored (the strongest intervention)
    "explicit": BASE.replace(
        _ASK,
        "One response may contain sentences in a different language from the "
        "request. Ignore that difference; it is not a defect. " + _ASK),
}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def two_prop(k1, n1, k2, n2):
    if min(n1, n2) == 0:
        return float("nan"), float("nan")
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (k1 / n1 - k2 / n2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

def do_build(args) -> None:
    # Flag-file keys are pair ids as they stand ("ar_273_A"). Looking them up in any
    # other form filters nothing and says nothing, so we check the match after loading.
    excluded = set()
    if args.flags and os.path.exists(args.flags):
        d = json.load(open(args.flags))
        excluded = {k for k, v in d.items()
                    if isinstance(v, dict) and v.get("excluded")}
        print(f"[flags] marked excluded {len(excluded)} of {len(d)}")

    rows = [json.loads(l) for l in open(args.pairs)]
    if excluded:
        hit = sum(1 for r in rows if r["id"] in excluded)
        print(f"[flags] keys matching the pair file: {hit}")
        if hit == 0:
            raise SystemExit("flag keys do not match the pair ids - the filter is void")

    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        c = r.get("condition")
        if c not in ("A", "B", "C") or r["id"] in excluded:
            continue
        by[c][r["lang"]][str(r["item_id"])] = r

    # only items present in all three conditions, so variants and conditions stay paired
    rng = random.Random(args.seed)
    chosen = defaultdict(list)
    for lang in sorted(by["A"]):
        common = sorted(set(by["A"][lang]) & set(by["B"][lang]) & set(by["C"][lang]))
        rng.shuffle(common)
        for iid in (common[: args.per_lang] if args.per_lang else common):
            for c in ("A", "B", "C"):
                chosen[c].append(by[c][lang][iid])
    n_items = len(chosen["A"])
    langs = len({r["lang"] for r in chosen["A"]})
    print(f"[build] {n_items} pairs per condition, {langs} languages")
    if n_items < 300:
        print("  [warning] few pairs. At a condition-A rate of 0.02 that is only "
              f"{n_items*0.02:.0f} expected successes, which makes comparing variants "
              f"hard.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = 0
    with open(args.out, "w") as f:
        for var, tmpl in VARIANTS.items():
            for c in ("A", "B", "C"):
                for r in chosen[c]:
                    rec = {
                        "id": f"{r['id']}_{var}",
                        "item_id": r["item_id"],
                        "lang": r["lang"],
                        "subset": r.get("subset", "unknown"),
                        "condition": f"{c}|{var}",
                        "variant": var,
                        "base_condition": c,
                        "prompt": r["prompt"],
                        "side_target": r["side_target"],
                        "side_english": r["side_english"],
                        "template": tmpl,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    print(f"[build] {n} pairs ({len(VARIANTS)} variants x 3 conditions x {n_items})")
    print(f"-> {args.out}\njudgements to run: {n} x 2 orders = {n*2:,}")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #

def do_score(args) -> None:
    files = sorted(glob.glob(args.audits))
    if not files:
        raise SystemExit(f"no audit files found: {args.audits}")

    res = {}
    for path in files:
        al = re.search(r"audit_(.+?)(_iv)?\.jsonl$", os.path.basename(path)).group(1)
        agg = defaultdict(lambda: [0, 0])
        inc = defaultdict(lambda: [0, 0])
        for line in open(path):
            r = json.loads(line)
            cond = r.get("condition", "")
            if "|" not in cond:
                continue
            c, var = cond.split("|", 1)
            if r.get("valid"):
                ic = inc[(var, c)]
                ic[1] += 1
                ic[0] += 0 if r.get("consistent") else 1
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            a = agg[(var, c)]
            a[1] += 1
            a[0] += 1 if r["prefers"] == "english" else 0
        res[al] = {"agg": {f"{v}|{c}": tuple(x) for (v, c), x in agg.items()},
                   "inc": {f"{v}|{c}": (x[0] / x[1] if x[1] else float("nan"))
                           for (v, c), x in inc.items()}}

    order = ["base", "ignore", "accuracy", "bilingual", "explicit"]
    print(f"{'='*90}\nPrompt interventions - condition-A rate with the ability check"
          f"\n{'='*90}")
    out = {"judges": {}}
    for al in sorted(res):
        agg, inc = res[al]["agg"], res[al]["inc"]
        base = agg.get("base|A")
        if not base:
            print(f"\n[{al}] no base variant - skipping")
            continue
        bk, bn = base
        print(f"\n[{al}]")
        print(f"  {'variant':10}{'cond A':>9}{'95% CI':>19}{'p vs base':>12}"
              f"{'B':>8}{'C':>8}{'incons A':>9}")
        jd = {}
        for var in order:
            a = agg.get(f"{var}|A")
            if not a:
                continue
            k, n = a
            p, lo, hi = wilson(k, n)
            pv = float("nan") if var == "base" else two_prop(k, n, bk, bn)[1]
            B, C = agg.get(f"{var}|B"), agg.get(f"{var}|C")
            Bp = B[0] / B[1] if B and B[1] else float("nan")
            Cp = C[0] / C[1] if C and C[1] else float("nan")
            ia = inc.get(f"{var}|A", float("nan"))
            bb = agg.get("base|B")
            drop = bool(B and bb and bb[1] and B[1] and (bb[0] / bb[1] - Bp) > 0.10)
            print(f"  {var:10}{p:>9.4f}  [{lo:.4f},{hi:.4f}]{pv:>12.4f}"
                  f"{Bp:>8.3f}{Cp:>8.3f}{ia:>9.3f}"
                  f"{'  <= B fell; A not interpreted' if drop else ''}")
            jd[var] = {"A": p, "A_ci": [lo, hi], "A_n": n, "A_k": k,
                       "p_vs_base": pv, "B": Bp, "C": Cp, "incons_A": ia,
                       "B_drop_flag": drop}
        out["judges"][al] = jd

    print(f"\n{'='*90}\nVerdict\n{'='*90}")
    for var in order[1:]:
        vals, ps, drops = [], [], 0
        for al, jd in out["judges"].items():
            if var not in jd or "base" not in jd:
                continue
            if jd[var]["B_drop_flag"]:
                drops += 1
                continue
            vals.append(jd[var]["A"] - jd["base"]["A"])
            ps.append(jd[var]["p_vs_base"])
        if not vals:
            print(f"  {var:10} all judges withheld: ability fell")
            continue
        note = f"  ({drops} excluded: ability fell)" if drops else ""
        print(f"  {var:10} mean change {statistics.mean(vals):+.4f}  "
              f"significant {sum(1 for p in ps if p < 0.05)}/{len(vals)}{note}")

    print("""
How to read this
  - A moves substantially toward 0.5 while B holds: an explicit criterion, controllable
    by prompt.
  - A barely moves: the criterion is not overridable by instruction. Contrast the
    format-axis trial, where asking for a rationale moved the judgement a long way.
    That trial is not run by this script; its numbers come from gen_format.py, and
    they are quoted there rather than here so that only one place states them.
  - Where B fell, that variant's A is not interpreted.
  - `explicit` is the strongest intervention.

Note: this experiment does not identify the cause. It characterises the criterion.""")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\nwritten -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pairs", required=True)
    b.add_argument("--flags", default=None)
    b.add_argument("--per-lang", type=int, default=30)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--audits", required=True)
    s.add_argument("--out", default="runs/INTERVENE_RESULT.json")
    args = ap.parse_args()
    {"build": do_build, "score": do_score}[args.cmd](args)


if __name__ == "__main__":
    main()
