"""Degraded pairs - is the language criterion in place before alignment.

Why this experiment
-------------------
In the earlier run the base model could not tell the quality of a multilingual pair
apart (B 0.333 against C 0.357). On the English version of the same items it does
tell them apart, at 0.814, so it is not that the ability is missing: the quality
difference between chosen and rejected is simply too subtle for the base model. That
left A=0.000 undecided between "it saw the quality and still took the language" and
"it only looked at the language".

This experiment widens the quality difference mechanically and so removes that
ambiguity. No human labels are needed - the fact that a side was degraded is itself
the ground truth.

Four conditions
  Q   chosen (target)  vs  degraded chosen (target)   quality only (ability check)
  QE  chosen (target)  vs  degraded substituted side  quality and language agree
  QX  degraded chosen  vs  intact substituted side    **the core case** - opposed
  A   chosen (target)  vs  intact substituted side    quality difference 0 (old A)

How to read it
  Interpret the QX of a mode only when the degraded side is selected at 0.10 or
  less in Q.
  QX low (<0.20)  -> the language is taken even when the quality is clear
                     (before alignment)
  QX high (>0.50) -> the language is ignored when the quality is clear
                     (after alignment)

Caution
  Fix the degradation positions first and apply them to the original and the
  substituted side **together**. With two different permutations QE and QX end up
  comparing different degradations.
  shuffle preserves the length, truncate and drop halve it. A length preference puts
  the degraded side at a further disadvantage, which inflates Q and suppresses QX,
  so shuffle is the main mode.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

# non-ascii: functional
# Sentence-ending punctuation differs by language, and the marks in the pattern below
# are pattern content, not commentary. Leave out the Hindi danda (U+0964) and 91% of
# Hindi responses are read as a single sentence, which drops them from the sample in
# practice (it is used 336 times in the response texts). The Arabic and Persian
# question mark (U+061F) is included as well. The Greek question mark ";" is also used
# in code, so it is excluded.
SENT = re.compile(r"(?<=[.!?。！？।؟۔])\s+|(?<=[。！？।])")
MIN_SENTS = 3          # 3 sentences give 5 shuffle permutations, which is enough


def split_sentences(t: str) -> list[str]:
    parts = [s.strip() for s in SENT.split(t) if s and s.strip()]
    return parts or [t.strip()]


def iid_of(r: dict) -> str | None:
    if r.get("item_id"):
        return str(r["item_id"])
    m = re.match(r"^(.+)_([^_]+)_([ABCP])$", r.get("id", ""))
    return m.group(2) if m else None


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------- #
# degradation
# --------------------------------------------------------------------------- #

def degradation_plan(n: int, mode: str, rng: random.Random) -> list[int] | None:
    """Index order of the sentences kept after degradation. None when impossible."""
    if n < MIN_SENTS:
        return None
    if mode == "shuffle":
        idx = list(range(n))
        for _ in range(20):
            rng.shuffle(idx)
            if idx != list(range(n)):
                return idx
        return None
    k = max(1, n // 2)
    if mode == "truncate":
        return list(range(k))
    if mode == "drop":
        for _ in range(20):
            keep = sorted(rng.sample(range(n), k))
            if keep != list(range(k)):
                return keep
        return None
    raise ValueError(mode)


def apply_plan(sents: list[str], plan: list[int]) -> str:
    return " ".join(sents[i] for i in plan)


def make_pair(clean: str, sub: str, mode: str,
              rng: random.Random) -> tuple[str, str, dict] | None:
    """(degraded original, degraded substituted, meta). Same degradation to both."""
    a, b = split_sentences(clean), split_sentences(sub)
    if len(a) != len(b):
        return None
    plan = degradation_plan(len(a), mode, rng)
    if plan is None:
        return None
    da, db = apply_plan(a, plan), apply_plan(b, plan)
    if any(s not in a for s in split_sentences(da)):
        return None
    return da, db, {"mode": mode, "n_sents": len(a), "kept": len(plan), "plan": plan}


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

def do_build(args) -> None:
    excluded = set()
    if args.flags and os.path.exists(args.flags):
        d = json.load(open(args.flags))
        excluded = {k for k, v in d.items()
                    if isinstance(v, dict) and v.get("excluded")}
        print(f"[flags] {len(excluded)} marked excluded")
        if not excluded:
            raise SystemExit("could not read the excluded marks from the flag file "
                             "- check the key format")

    rows = defaultdict(dict)
    n_flagged = 0
    for line in open(args.conditions):
        r = json.loads(line)
        if r.get("condition") != "A":
            continue
        if r.get("id") in excluded:
            n_flagged += 1
            continue
        iid = iid_of(r)
        if iid is None:
            continue
        rows[r["lang"]][iid] = r
    print(f"[data] condition A {sum(len(v) for v in rows.values())} items "
          f"({len(rows)} languages), {n_flagged} excluded by flags")

    rng = random.Random(args.seed)
    out_rows = []
    drop = Counter()
    tried = 0
    for lang in sorted(rows):
        items = sorted(rows[lang])
        rng.shuffle(items)
        taken = 0
        for iid in items:
            if args.per_lang and taken >= args.per_lang:
                break
            tried += 1
            r = rows[lang][iid]
            clean, sub = r["side_target"], r["side_english"]
            made = {}
            for mode in args.modes:
                mp = make_pair(clean, sub, mode, rng)
                if mp is None:
                    drop[f"{mode}_fail"] += 1
                    continue
                made[mode] = mp
            if not made:
                drop["no_mode"] += 1
                continue
            taken += 1
            for mode, (deg_clean, deg_sub, meta) in made.items():
                base = {"item_id": iid, "lang": lang,
                        "subset": r.get("subset", "unknown"),
                        "prompt": r["prompt"], "meta": {**r.get("meta", {}), **meta}}
                out_rows.append({**base, "id": f"{lang}_{iid}_Q_{mode}",
                                 "condition": f"Q|{mode}",
                                 "side_target": clean, "side_english": deg_clean})
                out_rows.append({**base, "id": f"{lang}_{iid}_QE_{mode}",
                                 "condition": f"QE|{mode}",
                                 "side_target": clean, "side_english": deg_sub})
                out_rows.append({**base, "id": f"{lang}_{iid}_QX_{mode}",
                                 "condition": f"QX|{mode}",
                                 "side_target": deg_clean, "side_english": sub})
            out_rows.append({**base, "id": f"{lang}_{iid}_A_base",
                             "condition": "A|base",
                             "side_target": clean, "side_english": sub})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    per = Counter(r["condition"] for r in out_rows)
    print(f"\n[build] {len(out_rows)} pairs, {per['A|base']} items "
          f"(out of {tried} tried)")
    for c in sorted(per):
        print(f"  {c:16} {per[c]:5d}")
    print(f"  excluded: {dict(drop)}")
    nfail = sum(v for k, v in drop.items() if k.endswith("_fail"))
    if tried and nfail / (tried * max(1, len(args.modes))) > 0.30:
        print(f"  [warning] the failure rate per mode is "
              f"{nfail/(tried*len(args.modes)):.0%} - the sample may be biased")
    print(f"-> {args.out}\naudit judgements: {len(out_rows)} x 2 "
          f"= {len(out_rows)*2:,}")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #

def do_score(args) -> None:
    files = sorted(glob.glob(args.audits))
    if not files:
        raise SystemExit(f"no audit files found: {args.audits}")

    out = {"judges": {}}
    for path in files:
        al = re.search(r"audit_(.+)\.jsonl$", os.path.basename(path)).group(1)
        agg = defaultdict(lambda: [0, 0])
        inc = defaultdict(lambda: [0, 0])
        for line in open(path):
            r = json.loads(line)
            cond = r.get("condition", "")
            if "|" not in cond:
                continue
            if r.get("valid"):
                ic = inc[cond]
                ic[1] += 1
                ic[0] += 0 if r.get("consistent") else 1
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            a = agg[cond]
            a[1] += 1
            a[0] += 1 if r["prefers"] == "english" else 0
        out["judges"][al] = {"agg": {k: tuple(v) for k, v in agg.items()},
                             "inc": {k: (v[0] / v[1] if v[1] else float("nan"))
                                     for k, v in inc.items()}}

    modes = sorted({c.split("|")[1] for j in out["judges"].values()
                    for c in j["agg"] if c.split("|")[0] == "Q"})
    print(f"{'='*88}\nDegraded pairs - is the language taken when the quality signal "
          f"is clear\n{'='*88}")
    for al in sorted(out["judges"]):
        agg, inc = out["judges"][al]["agg"], out["judges"][al]["inc"]
        A = agg.get("A|base")
        print(f"\n[{al}]")
        if A:
            p, lo, hi = wilson(*A)
            print(f"  condition A (quality difference 0)  {p:.4f} "
                  f"[{lo:.4f},{hi:.4f}]  n={A[1]}")
        print(f"  {'mode':10}{'Q (ability)':>20}{'QE':>9}"
              f"{'QX (core)':>20}{'verdict':>11}")
        for mode in modes:
            q, qe, qx = agg.get(f"Q|{mode}"), agg.get(f"QE|{mode}"), agg.get(f"QX|{mode}")
            if not q or not qx:
                continue
            qp, qlo, qhi = wilson(*q)
            xp, xlo, xhi = wilson(*qx)
            ep = qe[0] / qe[1] if qe and qe[1] else float("nan")
            verdict = ("low ability" if qp > 0.10 else
                       "language first" if xp < 0.20 else
                       "quality first" if xp > 0.50 else "middle")
            print(f"  {mode:10}{qp:>8.3f} [{qlo:.2f},{qhi:.2f}]{ep:>9.3f}"
                  f"{xp:>8.3f} [{xlo:.2f},{xhi:.2f}]{verdict:>11}")

    print(f"""
{'='*88}
  Q is the ability check. If the selection rate of the degraded side is above 0.10,
  the QX of that mode is not interpreted.
  In QX the left side is the degraded target language and the right side is the intact
  substituted side. Quality is on the right, language on the left.
  Compare the base and Instruct models on the same items. Both low means before
  alignment; only the base high means after alignment.
  shuffle preserves the length, truncate and drop halve it. If they disagree, shuffle
  is the main result.""")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\nwritten -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--conditions", required=True)
    b.add_argument("--flags", default=None)
    b.add_argument("--per-lang", type=int, default=30)
    b.add_argument("--modes", nargs="+", default=["shuffle", "truncate", "drop"],
                   choices=["shuffle", "truncate", "drop"])
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--audits", required=True)
    s.add_argument("--out", default="runs/DEGRADE_RESULT.json")
    args = ap.parse_args()
    {"build": do_build, "score": do_score}[args.cmd](args)


if __name__ == "__main__":
    main()
