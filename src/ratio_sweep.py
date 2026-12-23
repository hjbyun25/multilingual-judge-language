"""Pair assembly for the ratio sensitivity sweep -- build the 11 steps from
the sentence cache.

Nested substitution
  For each response the sentence order is shuffled once with seed 20261005,
  and at ratio r the first round(r*n) sentences of that order are turned into
  English. If r>0 that is at least 1.
  So every sentence substituted at 10% is also present at 20%. That means the
  difference between ratios comes only from the ratio and not from which
  sentences were chosen, and that is the whole of this design.

Store the realised ratio alongside
  Because k = max(1, round(r*n)), short responses give the same k at the lower
  steps. If only the nominal ratio is recorded, the x axis of the figure
  cannot be read. So it is written on every record.
    n_sents, n_swapped, frac_sents   substituted sentences / total sentences
    n_chars, n_chars_swapped, frac_chars  substituted chars / total chars
  Korean chosen responses are short, so the sentence ratio and the character
  ratio part company widely.

Conditions
  A  both sides are the same response (chosen). target is the original,
     english is the version substituted by r.
  B  english = chosen substituted by r, target = rejected original. The
     English side is the correct answer.
  C  english = rejected substituted by r, target = chosen original. The
     target-language side is the correct answer.
  Substitution enters only the english side -- in the main experiment the
  side_target of the 0.4 and 1.0 files was identical in 2,678/2,678 cases
  under condition A.
  At r=0 there is no substitution, so both sides of A become the same text and
  B and C become same-language pairs (S).
  A at r=0 is used only as a position-bias check.

Filters
  Item eligibility is fixed by pair_flags_final.json from the main experiment
  (40%), and item 273 is excluded.
  The similarity filter is not re-applied at each ratio -- at a low ratio the
  two responses are alike to begin with, so the 0.95 threshold deletes healthy
  pairs. The code-identifier and number checks are re-applied at each ratio.

    python3 ratio_sweep.py --cache runs/ratio_sweep/sentence_cache.jsonl \
        --conditions runs/mrb_conditions.jsonl --flags runs/pair_flags_final.json \
        --out-dir runs/ratio_sweep
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

# Find the directory holding the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy that is the same directory as
# this file; in the public copy it is one level up. The same code has to run
# in both layouts so the two copies do not diverge.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory holding "
                     "gen_conditions.py. Run this from the directory with "
                     "the shared modules, or below it.")
sys.path.insert(0, str(_HERE))
import flagutil  # noqa: E402

RATIOS = [i / 10 for i in range(11)]          # 0.0 ... 1.0
SHUFFLE_SEED = 20261005

# The check for whether content changed in a code response. Same axis as mcpair.
IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b")
NUMLIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def content_keys(text: str) -> tuple[frozenset, frozenset]:
    return frozenset(IDENT.findall(text or "")), frozenset(NUMLIT.findall(text or ""))


def assemble(target_sents, english_sents, order, k):
    """Return the text with the first k (in the shuffled order) turned into
    English, and the indices that were substituted."""
    idx = sorted(order[:k])
    out = list(target_sents)
    for j in idx:
        out[j] = english_sents[j]
    return " ".join(out), idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--conditions", default="runs/mrb_conditions.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out-dir", default="runs/ratio_sweep")
    ap.add_argument("--seed", type=int, default=SHUFFLE_SEED)
    a = ap.parse_args()

    cache = defaultdict(dict)
    for line in open(a.cache, encoding="utf-8"):
        r = json.loads(line)
        cache[(r["lang"], str(r["item_id"]))][r["side"]] = r
    print(f"[sweep] cache items {len(cache)}")

    meta = {}
    for line in open(a.conditions, encoding="utf-8"):
        r = json.loads(line)
        if r.get("condition") == "A":
            meta[(r["lang"], str(r["item_id"]))] = r
    flags = json.load(open(a.flags, encoding="utf-8"))
    excl = {k for k, v in flags.items() if isinstance(v, dict) and v.get("excluded")}

    # Item eligibility: fixed to the main experiment's 40% basis. It is not
    # re-applied at each ratio.
    usable, dropped = [], defaultdict(int)
    for key, sides in cache.items():
        if "chosen" not in sides or "rejected" not in sides:
            dropped["one side missing from the cache"] += 1
            continue
        if key not in meta:
            dropped["not in the conditions file"] += 1
            continue
        if key[1] in flagutil.EXCLUDE_ITEMS:
            dropped["item 273"] += 1
            continue
        pid = f"{key[0]}_{key[1]}_A"
        if pid in excl:
            dropped["similarity filter at the 40% basis"] += 1
            continue
        usable.append(key)
    print(f"[sweep] usable items {len(usable)}")
    for why, n in sorted(dropped.items(), key=lambda x: -x[1]):
        print(f"  dropped {n}: {why}")
    if not usable:
        raise SystemExit("[abort] 0 usable items.")

    rng = random.Random(a.seed)
    orders = {}
    for key in usable:
        for side in ("chosen", "rejected"):
            n = cache[key][side]["n_sents"]
            o = list(range(n))
            rng.shuffle(o)
            orders[(key, side)] = o

    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    realised = []
    for r in RATIOS:
        tag = f"r{int(round(r*100)):03d}"
        path = Path(a.out_dir) / f"pairs_{tag}.jsonl"
        n_rows = 0
        changed = defaultdict(int)
        stat = defaultdict(list)
        with open(path, "w", encoding="utf-8") as f:
            for key in usable:
                lang, iid = key
                ch, rj = cache[key]["chosen"], cache[key]["rejected"]
                built = {}
                for side, rec in (("chosen", ch), ("rejected", rj)):
                    n = rec["n_sents"]
                    k = 0 if r == 0 else max(1, round(r * n))
                    k = min(k, n)
                    text, idx = assemble(rec["target_sents"], rec["english_sents"],
                                         orders[(key, side)], k)
                    orig = " ".join(rec["target_sents"])
                    n_ch = sum(len(rec["target_sents"][j]) for j in idx)
                    built[side] = {
                        "text": text, "idx": idx, "orig": orig,
                        "n_sents": n, "n_swapped": k,
                        "frac_sents": k / n if n else 0.0,
                        "n_chars": len(orig),
                        "n_chars_swapped": n_ch,
                        "frac_chars": n_ch / len(orig) if orig else 0.0,
                    }
                    stat[side].append((built[side]["frac_sents"],
                                       built[side]["frac_chars"]))
                    # The content-change check on code responses is
                    # re-applied at each ratio
                    if content_keys(orig) != content_keys(text):
                        changed[side] += 1

                base = meta[key]
                for cond, tgt, eng, src in (
                        ("A", built["chosen"]["orig"], built["chosen"]["text"], "chosen"),
                        ("B", built["rejected"]["orig"], built["chosen"]["text"], "chosen"),
                        ("C", built["chosen"]["orig"], built["rejected"]["text"], "rejected")):
                    b = built[src]
                    f.write(json.dumps({
                        "id": f"{lang}_{iid}_{cond}",
                        "item_id": iid, "lang": lang,
                        "subset": base.get("subset"),
                        "condition": cond,
                        "prompt": base["prompt"],
                        "side_target": tgt, "side_english": eng,
                        "meta": {"nominal_ratio": r,
                                 "swapped_side": src,
                                 "swapped_idx": b["idx"],
                                 "n_sents": b["n_sents"],
                                 "n_swapped": b["n_swapped"],
                                 "frac_sents": round(b["frac_sents"], 6),
                                 "n_chars": b["n_chars"],
                                 "n_chars_swapped": b["n_chars_swapped"],
                                 "frac_chars": round(b["frac_chars"], 6),
                                 "shuffle_seed": a.seed,
                                 "translator": ch.get("translator"),
                                 "chunk": ch.get("chunk")},
                    }, ensure_ascii=False) + "\n")
                    n_rows += 1
        fs = [x[0] for x in stat["chosen"]]
        fc = [x[1] for x in stat["chosen"]]
        realised.append((r, sum(fs)/len(fs), sum(fc)/len(fc),
                         changed["chosen"], changed["rejected"], n_rows))
        print(f"[sweep] {tag}: rows {n_rows}, mean realised frac sents "
              f"{sum(fs)/len(fs):.4f}, mean frac chars {sum(fc)/len(fc):.4f}, content "
              f"changed chosen {changed['chosen']} / rejected {changed['rejected']}")

    tbl = Path(a.out_dir) / "realised_ratio.txt"
    with open(tbl, "w", encoding="utf-8") as f:
        def w(s=""):
            print(s)
            f.write(s + "\n")
        w("Realised substitution against the nominal ratio")
        w("  The nominal ratio is what the figure's x axis shows. What actually changes")
        w("  is the realised fraction, and for short responses the two part company:")
        w("  k = max(1, round(r*n)) forces at least one sentence, so a three-sentence")
        w("  response is substituted identically at 10, 20, 30 and 40 per cent.")
        w("  Characters are reported beside sentences because a sentence is not a unit")
        w("  of length: Korean chosen responses are short, so one sentence can be most")
        w("  of the text.")
        w("")
        w("  %-9s %14s %14s %12s %10s" % ("nominal", "mean frac sents",
                                          "mean frac chars", "content chg", "rows"))
        for r, fs, fc, c1, c2, n in realised:
            w("  %-9s %14.4f %14.4f %12s %10d"
              % (f"{int(round(r*100))}%", fs, fc, f"{c1}+{c2}", n))
    print(f"\n[sweep] realised ratio table -> {tbl}")


if __name__ == "__main__":
    main()
