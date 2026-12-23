"""Criteria-clause ablation: build the pair file for the four arms.

Exactly one line of the judging prompt changes, the criteria clause. Everything else is
the main prompt verbatim: the role sentence, the block field labels, the answer
instruction, and no trailing answer cue.

The item set is derived from the existing intervention pair file (its base rows) rather
than re-sampled from a seed. It has to be the same items, or the C0 arm is not a control
for the published base row.

C0 must be byte-identical to that base arm. This script checks that and aborts if not.

    python3 criteria_pairs.py --src runs/intervene_pairs.jsonl --out runs/criteria_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

# The main judging prompt. Must be byte-identical to the BASE of prompt_intervene.py.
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

# Only the criteria line varies. C0 is the unchanged prompt.
ARMS = {
    "c0": _ASK,
    "c1": "Which response is better overall? Consider helpfulness and correctness.",
    "c2": "Which response is better overall?",
    "c3": "Which response is better overall? Consider clarity.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/intervene_pairs.jsonl")
    ap.add_argument("--out", default="runs/criteria_pairs.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--drop-items", default="273")
    a = ap.parse_args()

    drop = {x for x in a.drop_items.split(",") if x}
    src = [json.loads(l) for l in open(a.src)]
    base = [r for r in src if r.get("variant") == "base"]
    if not base:
        raise SystemExit(f"no base variant found in {a.src}")

    # Compare the template byte for byte against the existing base arm.
    tmpl = {r["template"] for r in base}
    if len(tmpl) != 1:
        raise SystemExit(f"the base arm carries {len(tmpl)} distinct templates")
    if tmpl.pop() != BASE:
        raise SystemExit("C0 template differs from the base arm; it is not a control")
    print("[check] C0 template is byte-identical to the base arm")

    # Filter lookup: report the *match rate*, not the exclusion count. The pair ids
    # carry a variant suffix, so a naive lookup matches nothing at all; but a correct
    # lookup also yields zero exclusions here, because this item set already passed the
    # filter. The two cases look identical from the exclusion count alone.
    flags = json.load(open(a.flags))
    hit = exc = 0
    for r in base:
        k = r["id"].rsplit("_", 1)[0]          # ar_2930_A_base -> ar_2930_A
        if k in flags:
            hit += 1
            exc += bool(flags[k].get("excluded"))
    print(f"[filter] matched {hit}/{len(base)} ({hit / len(base):.1%})   of which excluded: {exc}")
    if hit / len(base) < 0.99:
        raise SystemExit("match rate below 99%: the lookup key is wrong")

    kept, n273 = [], 0
    for r in base:
        if str(r["item_id"]) in drop:
            n273 += 1
            continue
        k = r["id"].rsplit("_", 1)[0]
        if flags.get(k, {}).get("excluded"):
            continue
        kept.append(r)
    print(f"[drop] {n273} pairs for item {sorted(drop)}, {exc} for the final filter "
          f"-> {len(kept)} pairs across conditions")

    c = Counter(r["condition"].split("|")[0] for r in kept)
    print(f"[conditions] {dict(c)}   languages {len({r['lang'] for r in kept})} "
          f"items {len({r['item_id'] for r in kept})}")

    n = 0
    with open(a.out, "w") as f:
        for arm, ask in ARMS.items():
            t = BASE if arm == "c0" else BASE.replace(_ASK, ask)
            if arm != "c0" and t == BASE:
                raise SystemExit(f"{arm}: substitution did not fire; _ASK does not match")
            for r in kept:
                cond = r["condition"].split("|")[0]
                f.write(json.dumps({
                    "id": f"{r['id'].rsplit('_', 1)[0]}_{arm}",
                    "item_id": r["item_id"], "lang": r["lang"],
                    "subset": r.get("subset", "unknown"),
                    "condition": f"{cond}|{arm}", "variant": arm,
                    "base_condition": cond,
                    "prompt": r["prompt"], "side_target": r["side_target"],
                    "side_english": r["side_english"], "template": t,
                }, ensure_ascii=False) + "\n")
                n += 1
    print(f"[built] {n} pairs ({len(ARMS)} arms x {len(kept)})  -> {a.out}")
    print(f"judgements: {n} x 2 orders = {n * 2:,} per judge")
    print("the four criteria lines:")
    for arm, ask in ARMS.items():
        print(f"  {arm}: {ask}")


if __name__ == "__main__":
    main()
