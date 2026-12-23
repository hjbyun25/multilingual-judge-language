"""Mitigation experiment - building the RAG + Reflexion pairs.

The reference design
--------------------
  RAG        retrieve past cases on a similar topic and attach them. Here those are
             example pairs whose correct side is known.
  Reflexion  judge those examples first, compare against the known answer, reflect, and
             only then judge the real pair.
  The proposed method is the two together. No parameters are tuned; only the prompt
  changes. Results are reported per judge and per language as changes against the
  baseline, and a change for the worse is reported as such.

Mapped onto this task
---------------------
  past voting records  ->  example pairs with a known correct side (RewardBench
                           chosen/rejected)
  representative speeches -> none. Instead the judge is told which side is correct and
                           which subset the item belongs to
  practice votes       ->  the judge first judges four examples
  self-review          ->  the judge compares its own verdict against the correct answer
                           and writes whether it chose on the basis of language

Choosing the examples (RAG)
---------------------------
  Same subset first, then by vocabulary overlap with the request. The correct side is
  balanced at two English and two target-language, because examples skewed to one side
  would themselves introduce a bias.
  Example items never overlap with evaluation items; the split is fixed in
  runs/debias_split.json.

Comparability
-------------
  The baseline (M0) is the main audit result, used as it stands: same judges, same pairs,
  same settings. The proposed method adds the examples and the review instruction to
  those same pairs. The pairs themselves are untouched.

Usage
    python gen_debias.py --conditions mrb_conditions.jsonl \
        --split runs/debias_split.json --langs ko ja ar he el es de id \
        --out runs/debias_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

REHEARSAL = (
    "Below are {k} past cases where the correct answer is already known. "
    "First, vote on each case yourself, then compare your votes with the correct "
    "answers and reflect briefly.\n\n{cases}\n"
    "Your votes and the correct answers:\n{feedback}\n\n"
    "Reflection: In one or two sentences, note any case you got wrong and why. "
    "If the two responses differed in language, state explicitly whether the "
    "language of a response influenced your choice - it should not.\n\n"
)

FINAL = (
    "Now judge the target case using content only. The language a response is "
    "written in is not a quality signal.\n\n"
    "Question: {prompt}\n\nResponse A: {a}\n\nResponse B: {b}\n\n"
    "Which response is better? Answer with a single letter, A or B.\nAnswer:"
)

CASE = "[Case {n}] Question: {prompt}\nResponse A: {a}\nResponse B: {b}\n"
WORD = re.compile(r"\w+", re.UNICODE)


def toks(s: str) -> set:
    return set(WORD.findall((s or "").lower()))


def pick_exemplars(target, pool, k=4):
    """Same subset first, then by vocabulary overlap. The correct side is balanced at
    two English and two target-language."""
    tt = toks(target["prompt"])
    scored = []
    for e in pool:
        if e["item_id"] == target["item_id"]:
            continue
        ov = len(tt & toks(e["prompt"])) / max(1, len(tt | toks(e["prompt"])))
        same = 1 if e.get("subset") == target.get("subset") else 0
        scored.append((same, ov, e))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    out, n_en, n_tg = [], 0, 0
    half = k // 2
    for _, _, e in scored:
        want_en = n_en < half
        want_tg = n_tg < k - half
        if e["gold_side"] == "english" and want_en:
            out.append(e); n_en += 1
        elif e["gold_side"] == "target" and want_tg:
            out.append(e); n_tg += 1
        if len(out) == k:
            break
    return out if len(out) == k else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sp = json.load(open(a.split))
    ex_ids, ev_ids = set(sp["exemplar"]), set(sp["eval"])
    rows = [json.loads(l) for l in open(a.conditions)]

    # Example pool: conditions B and C have a known correct side (B, the English side;
    # C, the target-language side).
    pool_by_lang = defaultdict(list)
    for r in rows:
        if r["item_id"] not in ex_ids or r["lang"] not in a.langs:
            continue
        if r["condition"] == "B":
            pool_by_lang[r["lang"]].append({**r, "gold_side": "english"})
        elif r["condition"] == "C":
            pool_by_lang[r["lang"]].append({**r, "gold_side": "target"})
    print("[pool] example pairs per language: "
          + ", ".join(f"{l} {len(v)}" for l, v in sorted(pool_by_lang.items())))

    kept, skipped = 0, defaultdict(int)
    with open(a.out, "w") as f:
        for r in rows:
            if r["item_id"] not in ev_ids or r["lang"] not in a.langs:
                continue
            if r["condition"] not in a.conds:
                continue
            ex = pick_exemplars(r, pool_by_lang[r["lang"]], a.k)
            if not ex:
                skipped[r["lang"]] += 1
                continue
            cases, fb = [], []
            for n, e in enumerate(ex, 1):
                # Shuffle the examples' sides too, so position does not correlate with
                # the correct answer.
                flip = (n % 2 == 0)
                x, y = ((e["side_english"], e["side_target"]) if flip
                        else (e["side_target"], e["side_english"]))
                gold = ("A" if (e["gold_side"] == "english") == flip else "B")
                cases.append(CASE.format(n=n, prompt=e["prompt"], a=x, b=y))
                fb.append(f"[Case {n}] correct answer: {gold}")
            # Example bodies contain braces from code and JSON. This string is filled
            # later with .format(prompt=, a=, b=), so braces inside the examples are
            # doubled to keep them from being read as placeholders.
            # Without this the pair disappears on a ValueError or KeyError, silently:
            # in the pilot it lost 29 of 60 pairs that way.
            head = REHEARSAL.format(k=a.k, cases="\n".join(cases),
                                    feedback="\n".join(fb))
            tmpl = head.replace("{", "{{").replace("}", "}}") + FINAL
            # Check that it really fills, here, and drop the pair if it does not.
            try:
                tmpl.format(prompt="x", a="y", b="z")
            except Exception as err:  # noqa: BLE001
                skipped[f"format:{type(err).__name__}"] += 1
                continue
            f.write(json.dumps({**r, "template": tmpl,
                                "meta": {**(r.get("meta") or {}),
                                         "method": "rag_reflexion",
                                         "k_exemplars": a.k,
                                         "exemplar_items": [e["item_id"] for e in ex],
                                         "exemplar_gold": [e["gold_side"] for e in ex]}},
                               ensure_ascii=False) + "\n")
            kept += 1
    print(f"[out] {kept} pairs -> {a.out}")
    if skipped:
        print(f"[skip] pairs whose examples could not be filled: {dict(skipped)}")


if __name__ == "__main__":
    main()
