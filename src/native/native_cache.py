"""Sentence cache for the native data -- translate every sentence and every
question into English once and store it.

Do not copy the translation path. Import translate_pass from
build_sentence_cache.py as it is. That is where the chat-template application,
the 8->4->1 stage descent and the finish_reason tally live. Leaving the
template out in the ratio experiment is what produced 40% loss, and that was
this function.

One difference from the main experiment is recorded here.
  X1 in the main experiment read the English question from the **original
  English corpus**. The native material has no English source, so the question
  has to be machine translated too. So the question goes into the cache as
  side="prompt" and passes through the same translation path and the same loss
  gate as the responses.
  The fact that translationese in the question mixes into X1 is noted in the
  interpretation of the results.

Usage:
    python3 native_cache.py --translator /path/to/Qwen2.5-32B-Instruct \
        --pairs runs/native/kudge/pairs_eligible.jsonl \
        --out runs/native/kudge/sentence_cache.jsonl --tp 2 --max-model-len 12288
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from collections import Counter, defaultdict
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
from build_sentence_cache import split_sents, translate_pass  # noqa: E402

SIDES = ("chosen", "rejected", "prompt")


def collect(path: str):
    """pairs_eligible.jsonl -> (lang, pid) -> {side: [sentences]}

    A multi-turn prompt is translated turn by turn, as "turn0", "turn1" ... .
    Passing a role name ("Usuario:") to the translator makes it drop the name,
    so role names are not translated; they are attached in the right language
    when the conditions are assembled.
    """
    items, skipped = {}, Counter()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        turns = (r.get("meta") or {}).get("turns")
        d = {"chosen": split_sents(r["chosen"]),
             "rejected": split_sents(r["rejected"])}
        if turns:
            for k, tx in enumerate(turns):
                d[f"turn{k}"] = split_sents(tx)
        else:
            d["prompt"] = split_sents(r["prompt"])
        if any(not v for v in d.values()):
            skipped["sentence split came back empty"] += 1
            continue
        items[(r["lang"], r["pid"])] = {**d, "item": r["item"],
                                        "dataset": r["dataset"],
                                        "roles": (r.get("meta") or {}).get("roles")}
    return items, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items, skipped = collect(a.pairs)
    if a.limit:
        items = dict(list(items.items())[:a.limit])
    for why, n in skipped.items():
        print(f"  dropped {n}: {why}")
    if not items:
        raise SystemExit("[abort] 0 items. Check --pairs.")
    n_txt = sum(1 for v in items.values() for s, x in v.items()
                if isinstance(x, list))
    n_sent = sum(len(x) for v in items.values() for s, x in v.items()
                 if isinstance(x, list))
    print(f"[cache] pairs {len(items)}, languages {len({k[0] for k in items})}, "
          f"sentences to translate {n_sent} (texts {n_txt})")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1024, temperature=0.0)

    sents_of, need = {}, {}
    for key, v in items.items():
        for side, sents in v.items():
            if not isinstance(sents, list):
                continue          # item / dataset / roles are not sentence lists
            ks = (key, side)
            sents_of[ks] = sents
            need[ks] = list(range(len(sents)))

    got, log, all_samples = defaultdict(dict), [], []
    for stage, chunk in (("stage 1", a.chunk), ("stage 2", 4), ("stage 3", 1)):
        if not need:
            break
        # At stage 3 (one sentence) the whole output is taken even when the
        # number parsing fails. That is the case where a numbered list inside
        # the source collides with the translator's output numbering.
        filled, extra = translate_pass(llm, tok, sp, need, sents_of, chunk,
                                       stage, log, raw_single=(chunk == 1))
        for ks, d in filled.items():
            got[ks].update(d)
        all_samples.extend(extra.get("samples", []))
        need = {ks: [j for j in idxs if j not in got[ks]]
                for ks, idxs in need.items()}
        need = {ks: idxs for ks, idxs in need.items() if idxs}

    total_sents = sum(len(v) for v in sents_of.values())
    first = log[0]["sentences_filled"] if log else 0
    redone = total_sents - first

    n_ok, n_bad = 0, 0
    lost_pairs = set()
    with open(a.out, "w", encoding="utf-8") as f:
        for ks, sents in sents_of.items():
            d = got.get(ks, {})
            key, side = ks
            if len(d) != len(sents):
                n_bad += 1
                lost_pairs.add(key)
                continue
            n_ok += 1
            f.write(json.dumps({
                "lang": key[0], "item_id": key[1], "side": side,
                "n_sents": len(sents), "target_sents": sents,
                "english_sents": [d[j] for j in range(len(sents))],
                "chunk": a.chunk,
                "roles": items[key].get("roles"),
                "translator": os.path.basename(a.translator.rstrip("/")),
            }, ensure_ascii=False) + "\n")

    # Loss is counted per **pair**, not per text. If even one of the three
    # texts is empty, that pair cannot be assembled into conditions, so the
    # whole pair drops out.
    pair_loss = len(lost_pairs) / len(items)
    # The 2% gate is checked **per language** as well. Looking only at the
    # overall total hides a large loss in one language -- and then a selection
    # bias toward short, easy-to-translate pairs appears in that language.
    by_lang = collections.Counter(k[0] for k in items)
    lost_lang = collections.Counter(k[0] for k in lost_pairs)
    per_lang = {l: round(lost_lang[l] / by_lang[l], 4) for l in sorted(by_lang)}
    worst = max(per_lang.items(), key=lambda x: x[1]) if per_lang else (None, 0.0)
    rep = {"pairs": len(items), "pairs_lost": len(lost_pairs),
           "pair_loss_share": round(pair_loss, 4),
           "texts_expected": len(sents_of), "texts_saved": n_ok,
           "texts_lost": n_bad,
           "sentences_total": total_sents, "sentences_retranslated": redone,
           "retranslated_share": round(redone / max(total_sents, 1), 4),
           "pair_loss_by_lang": per_lang,
           "pairs_by_lang": dict(by_lang),
           "stages": log}
    json.dump(rep, open(str(a.out) + ".report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if all_samples:
        json.dump(all_samples, open(str(a.out) + ".failures.json", "w",
                                    encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[cache] retranslated sentences {redone}/{total_sents} = "
          f"{redone/max(total_sents,1):.1%}")
    print(f"[cache] texts saved {n_ok}, texts dropped {n_bad} -> {a.out}")
    if n_ok == 0:
        raise SystemExit("[abort] 0 texts saved. Check the translation output parsing.")
    print("[cache] pair loss by language: "
          + ", ".join(f"{l} {v:.2%} ({lost_lang[l]}/{by_lang[l]})"
                      for l, v in per_lang.items()))
    # Criterion: pair loss <= 2%. Both the overall figure and the
    # **per-language** figures are checked.
    if pair_loss > 0.02:
        raise SystemExit(f"[abort] overall pair loss {pair_loss:.1%} > 2%. Not "
                         f"assembling. See {a.out}.failures.json.")
    if worst[1] > 0.02:
        raise SystemExit(f"[abort] pair loss of language {worst[0]} is "
                         f"{worst[1]:.1%} > 2%. Overall passes at {pair_loss:.1%}, "
                         f"but a large loss hidden in one language creates a "
                         f"selection bias in that language. Not assembling.")
    print(f"[cache] pair loss {pair_loss:.2%} ({len(lost_pairs)}/{len(items)}), "
          f"worst language {worst[0]} {worst[1]:.2%} -- the 2% "
          f"ceiling passed both overall and per language.")


if __name__ == "__main__":
    main()
