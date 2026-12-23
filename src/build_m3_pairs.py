"""Builds the M3 pair files - M0', M3a and M3b.

Why this is a script
--------------------
The first version was a heredoc, which is why a defect in the exemplar design escaped
code review. All four exemplars had "B" as the correct answer: turning on flip_sides
flipped gold_side along with the responses, so the two cases that were the same pair with
the sides swapped named opposite texts as correct. Swapping positions does not change
which answer is better.

Run as it stood, the exemplars would have taught "pick B" rather than language neutrality.
Our measurement judges every pair twice with the order swapped, so a position bias either
destroys the consistency rate or, worse, randomises the judgements independently of
language and looks like recovery.

Exemplar design, second version
-------------------------------
Slot (is English in slot A or B) crossed with direction (is the English side better or the
target-language side), each of the four cells used once. That gives

    (English in B, English better)  -> correct answer B
    (English in B, target better)   -> correct answer A
    (English in A, target better)   -> correct answer B
    (English in A, English better)  -> correct answer A

so the correct letter is 2:2, the direction is 2:2 and the slot is 2:2 **by
construction**. The order is B A B A, which alternates the correct letter.

The four items are all different: two from condition B (the English side is better) and
two from condition C (the target-language side is better). They are drawn from the 19
items that do not overlap the evaluation set, taking the first two by item id among the
pairs that pass the final filter, which makes the choice deterministic.

Usage
-----
    python3 build_m3_pairs.py --out-dir runs            # exemplars + M0' + M3a
    python3 build_m3_pairs.py --out-dir runs \
        --reflections runs/m3_reflections_<alias>.json \
        --m3b-out runs/m3_pairs_m3b_<alias>.jsonl        # M3b, one per judge
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LANGS = ["ar", "de", "el", "es", "he", "id", "ja", "ko"]

# (slot English goes in, direction of the correct answer) - this order is what is frozen
SLOTS = [("B", "english"), ("B", "target"), ("A", "target"), ("A", "english")]
COND_OF = {"english": "B", "target": "C"}   # condition B: the English side is better


def esc(s: str) -> str:
    """Escape braces so format() cannot consume them. This cost 29 of 60 pairs once."""
    return s.replace("{", "{{").replace("}", "}}")


def build_exemplars(cond_path: str, split_path: str, flags_path: str | None):
    """Pick four exemplars per language. Returns the **basis for the choice**, not the
    texts."""
    ex_items = {str(x) for x in json.load(open(split_path))["exemplar"]}
    # Stop when the filter file is missing. Carrying on silently would let pairs that
    # the final filter removes serve as exemplars - which nearly happened once, when the
    # file existed only on the server.
    if not (flags_path and Path(flags_path).exists()):
        raise SystemExit(f"the final filter file is missing: {flags_path}")
    d = json.load(open(flags_path))
    excluded = {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}
    print(f"[filter] marked excluded {len(excluded)}/{len(d)}")

    pool = defaultdict(dict)          # lang -> (cond, item) -> record
    for line in open(cond_path):
        r = json.loads(line)
        if (r.get("lang") in LANGS and r.get("condition") in ("B", "C")
                and str(r.get("item_id")) in ex_items):
            if f"{r['lang']}_{r['item_id']}_A" in excluded:
                continue
            pool[r["lang"]][(r["condition"], str(r["item_id"]))] = r

    picks, texts = {}, {}
    for lang in LANGS:
        avail = defaultdict(list)
        for (cond, item) in sorted(pool[lang], key=lambda t: (t[0], int(t[1]))):
            avail[cond].append(item)
        used, cases = set(), []
        for n, (eng_slot, gold_dir) in enumerate(SLOTS, 1):
            cond = COND_OF[gold_dir]
            item = next(i for i in avail[cond] if i not in used)
            used.add(item)
            r = pool[lang][(cond, item)]
            gold_letter = eng_slot if gold_dir == "english" else ("A" if eng_slot == "B" else "B")
            cases.append({"n": n, "lang": lang, "item_id": item, "condition": cond,
                          "english_slot": eng_slot, "gold_side": gold_dir,
                          "gold_letter": gold_letter})
            a = r["side_english"] if eng_slot == "A" else r["side_target"]
            b = r["side_target"] if eng_slot == "A" else r["side_english"]
            texts.setdefault(lang, []).append({"prompt": r["prompt"], "a": a, "b": b})
        picks[lang] = cases
        letters = [c["gold_letter"] for c in cases]
        assert letters.count("A") == 2 and letters.count("B") == 2, (lang, letters)
        assert len({c["item_id"] for c in cases}) == 4, (lang, cases)
    return picks, texts


def render_cases(P, texts_l) -> tuple[str, str]:
    ct = P["_case_template"]
    block = "".join(ct.format(n=i + 1, prompt=esc(t["prompt"]), a=esc(t["a"]), b=esc(t["b"]))
                    for i, t in enumerate(texts_l))
    return block, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="mrb_conditions.jsonl")
    ap.add_argument("--eval-pairs", default="runs/debias_pairs.jsonl")
    ap.add_argument("--s-pairs", default="runs/debias_S_pairs.jsonl")
    ap.add_argument("--split", default="runs/debias_split.json")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--prompts", default="runs/m3_prompts.json")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--exemplars-out", default="runs/m3_exemplars.json")
    ap.add_argument("--reflections", default=None)
    ap.add_argument("--m3b-out", default=None)
    a = ap.parse_args()

    P = json.load(open(a.prompts))
    picks, texts = build_exemplars(a.conditions, a.split, a.flags)
    json.dump(picks, open(a.exemplars_out, "w"), ensure_ascii=False, indent=1)
    print(f"[exemplars] {a.exemplars_out}  {len(picks)} languages x 4 cases")
    for lang in LANGS:
        c = picks[lang]
        print(f"   {lang}  " + "  ".join(
            f"{x['n']}:{x['item_id']}({x['condition']},English={x['english_slot']},"
            f"correct={x['gold_letter']})"
            for x in c))

    # The pairs to be judged: B and C from the evaluation set, S from the M0-S set.
    rows = []
    for p, conds in ((a.eval_pairs, ("B", "C")), (a.s_pairs, ("S",))):
        seen = set()
        for line in open(p):
            r = json.loads(line)
            if r["condition"] not in conds or r["id"] in seen:
                continue
            seen.add(r["id"])
            rows.append(r)
    print(f"[target] {len(rows)} pairs " +
          str({c: sum(1 for r in rows if r['condition'] == c) for c in ('B', 'C', 'S')}))

    refl = json.load(open(a.reflections)) if a.reflections else None
    outs = {"m0p": Path(a.out_dir) / "m3_pairs_m0p.jsonl",
            "m3a": Path(a.out_dir) / "m3_pairs_m3a.jsonl"}
    if a.m3b_out:
        outs = {"m3b": Path(a.m3b_out)}

    cases_of, gold_of = {}, {}
    for lang in LANGS:
        cases_of[lang], _ = render_cases(P, texts[lang])
        gold_of[lang] = "  ".join(f"[Case {c['n']}] {c['gold_letter']}" for c in picks[lang])

    for name, path in outs.items():
        n = 0
        with open(path, "w") as f:
            for r in rows:
                lang = r["lang"]
                if name == "m0p":
                    t = P["M0p_second"]
                elif name == "m3a":
                    t = P["M3a_second"].format(k=4, cases=cases_of[lang], gold=gold_of[lang],
                                               prompt="{prompt}", a="{a}", b="{b}")
                else:
                    t = P["M3b_second"].format(k=4, cases=cases_of[lang], gold=gold_of[lang],
                                               reflection=esc(refl[lang]),
                                               prompt="{prompt}", a="{a}", b="{b}")
                t.format(prompt="x", a="y", b="z")     # checked on every pair
                # The source pair file's meta still holds leftovers from an earlier M3
                # attempt (method: rag_reflexion, exemplar_items: the old duplicated
                # design). Left in place, someone later reads them as the record. They
                # are overwritten.
                meta = {k: v for k, v in (r.get("meta") or {}).items()
                        if not k.startswith("exemplar") and k != "method"}
                meta["method"] = name
                if name != "m0p":
                    meta["k_exemplars"] = 4
                    meta["exemplars"] = picks[lang]
                    meta["exemplars_version"] = 2
                else:
                    meta.pop("k_exemplars", None)
                f.write(json.dumps({**r, "meta": meta, "template": t, "method": name},
                                   ensure_ascii=False) + "\n")
                n += 1
        print(f"[{name}] {path}  {n} pairs")


if __name__ == "__main__":
    main()
