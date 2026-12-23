"""Sentence cache for ratio sensitivity -- translate every sentence into English
once and store it.

Why a cache
  Changing the ratio changes which subset of sentences gets substituted. Re-running
  the translation for every ratio costs 11x, and worse, it mixes the nondeterminism
  of translation into the differences between the ratios.
  If we translate every sentence once and assemble the per-ratio responses out of
  the cache, the differences between ratios come only from the ratio.

Where the source text comes from
  From the existing condition file (mrb_conditions.jsonl). We do not re-read the
  corpus.
  The mapping (verified with ko_3776):
    target-language chosen   = side_target of condition A (= side_target of
                               condition C)
    target-language rejected = side_target of condition B
    The substitution goes into the side_english side only -- side_target of the 0.4
    file and of the 1.0 file were identical in 2,678/2,678 cases under condition A.
  This way the items and the source text are the same as in the paper. Re-extracting
  from the corpus would give a different sample.

Translation setup
  The prompt, the parser, the sampling and the sentence splitting are imported from
  gen_conditions.py. They are not copied. Keeping the same prompt in two places
  makes them diverge, and then the cache's translations differ from the paper's
  translations.

Failures are not discarded; they are re-translated in a cascade
  parse_numbered is all-or-nothing per chunk. If a single line is off in an
  8-sentence chunk, 8 sentences are lost, and a long response has many chunks, so it
  is more likely to be thrown away. Discarding that way drops more of the long
  responses and so **changes the item composition** -- the items on the curve differ
  from the paper's items and the 40% comparison becomes meaningless. In the first
  version only 326 of 793 items actually survived.
  So we step down until it is filled: 8 sentences -> only the failures at 4
  sentences -> 1 sentence if that still fails.
  1 sentence cannot mismatch in count, so in the end every sentence gets filled.
  We count finish_reason at each stage. length means the output was cut off, and
  stop means a format problem -- we need those counts to tell the causes apart.

    python3 build_sentence_cache.py --translator /path/to/Qwen2.5-32B-Instruct \
        --conditions mrb_conditions.jsonl --langs ar de el es he id ja ko \
        --out runs/ratio_sweep/sentence_cache.jsonl --tp 2
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Find the directory that holds the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy it is the same directory as this file;
# in the released copy it is one level up.
# The same code has to run in both layouts so that the copies do not diverge.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory holding gen_conditions.py. "
                     "Run from the shared modules' directory or a subdirectory of it.")
sys.path.insert(0, str(_HERE))
from gen_conditions import SENT, TRANSLATE_EN, parse_numbered  # noqa: E402


def split_sents(text: str) -> list[str]:
    return [s for s in SENT.split(text or "") if s.strip()]


def collect(path: str, langs: set[str] | None):
    """(lang, item) -> {"chosen": [sentence], "rejected": [sentence], "prompt": str}"""
    by = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if langs and r.get("lang") not in langs:
            continue
        c = r.get("condition")
        if c not in ("A", "B", "C"):
            continue
        by[(r["lang"], str(r["item_id"]))][c] = r
    out = {}
    skipped = defaultdict(int)
    for key, d in by.items():
        if "A" not in d or "B" not in d:
            skipped["condition A or B missing"] += 1
            continue
        chosen = d["A"]["side_target"]
        rejected = d["B"]["side_target"]
        # A and C must share the same target; if not, the mapping broke -- drop it.
        if "C" in d and d["C"]["side_target"] != chosen:
            skipped["side_target of A and C differ"] += 1
            continue
        cs, rs = split_sents(chosen), split_sents(rejected)
        if not cs or not rs:
            skipped["sentence split came out empty"] += 1
            continue
        out[key] = {"chosen": cs, "rejected": rs, "prompt": d["A"]["prompt"],
                    "subset": d["A"].get("subset")}
    return out, skipped



def translate_pass(llm, tok, sp, need, sents_of, chunk, stage, log,
                   prompt_of=None, raw_single=False):
    """Translate the sentence indices that need filling in groups of chunk, and
    return what was filled.

    need: (key, side) -> sorted list of indices that have no English version yet
    What it returns: filled[(key, side)][idx] = English sentence

    prompt_of: at the default None, translate into English with TRANSLATE_EN -- the
        ratio sweep's call sites do not pass this argument, so the behavior stays as
        it was. If a function is given, the string returned by
        prompt_of(ks, numbered) is used as the translation request.
        Used for the forward translation that sends the English source text into the
        target language (LLMBar). The argument exists so that the translation path
        is not copied into two places -- only the prompt branches, while the chat
        template, the stage cascade and the finish_reason tally stay in one place.
    raw_single: at the default False, it is as it has been so far (the ratio sweep's
        call sites do not pass this argument). At True, when chunk == 1, the whole
        output is taken as the translation of that one sentence even if the numbered
        parsing fails.
        Why this is needed: this function's docstring says "1 sentence cannot
        mismatch in count, so in the end every sentence gets filled", but in
        practice it does mismatch. If a single source sentence has a numbered list
        inside it (text like "1. 2. 3. ..." followed by a Korean phrase meaning "as
        you can see"), the translator emits the numbers over several lines and
        parse_numbered(txt, 1) discards it for a count mismatch. On
        MM-Eval, 8 of the 54 cases at the 1-sentence stage failed this way and the
        Spanish pair loss became 4.3% (the per-language 2% gate caught it). All 41
        had finish_reason stop, so it was a format conflict and not truncation.
        At chunk == 1 there is nothing to align, so the whole output is exactly the
        translation of that sentence. When it came back as a single line only, the
        leading "1. " is the number we added, so we strip it off.
    """
    reqs, tasks = [], []
    for ks, idxs in need.items():
        sents = sents_of[ks]
        for off in range(0, len(idxs), chunk):
            part_idx = idxs[off:off + chunk]
            part = [sents[j] for j in part_idx]
            numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(part))
            reqs.append(TRANSLATE_EN.format(numbered=numbered)
                        if prompt_of is None else prompt_of(ks, numbered))
            tasks.append((ks, part_idx))
    if not reqs:
        return {}, {}
    print(f"[cache] {stage}: {chunk}-sentence chunks, {len(reqs)} calls translated")
    # Apply the chat template. Same path as gen_conditions.run(). Without it the
    # Instruct model does not take the instruction and just continues the prompt --
    # it goes on numbering 2, 3 and keeps writing in the source language. That is
    # how we got a 40% loss, with the 1-sentence stage filling only 1.3%. Leaving
    # the template out was the cause.
    texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True)
             for p in reqs]
    outs = llm.generate(texts, sp)

    filled = defaultdict(dict)
    reasons = Counter()
    samples = []
    for (ks, part_idx), o in zip(tasks, outs):
        txt = o.outputs[0].text
        en = parse_numbered(txt, len(part_idx))
        if en is None and raw_single and len(part_idx) == 1:
            body = txt.strip()
            lines = [l for l in body.split("\n") if l.strip()]
            if len(lines) == 1:
                body = re.sub(r"^\s*1[.)]\s*", "", lines[0]).strip()
            if body:
                en = [body]
        if en is None:
            reasons[o.outputs[0].finish_reason or "none"] += 1
            if len(samples) < 20:
                samples.append({"lang": ks[0][0], "item_id": ks[0][1], "side": ks[1],
                                "chunk": chunk, "k": len(part_idx),
                                "finish": o.outputs[0].finish_reason,
                                "n_tokens": len(o.outputs[0].token_ids),
                                "raw": txt[:800]})
            continue
        for j, t in zip(part_idx, en):
            filled[ks][j] = t
    done = sum(len(v) for v in filled.values())
    want = sum(len(v) for v in need.values())
    log.append({"stage": stage, "chunk": chunk, "calls": len(reqs),
                "sentences_wanted": want, "sentences_filled": done,
                "failed_calls": sum(reasons.values()),
                "finish_reason": dict(reasons)})
    print(f"[cache] {stage}: filled {done}/{want} sentences, "
          f"{sum(reasons.values())} failed calls finish={dict(reasons) or 'none'}")
    return filled, {"samples": samples}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", required=True)
    ap.add_argument("--conditions", default="mrb_conditions.jsonl")
    ap.add_argument("--langs", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=8,
                    help="Sentences per call. Too long gets truncated at max_tokens")
    ap.add_argument("--only-ids", default=None,
                    help="Restrict (lang, item_id) to those in this jsonl")
    ap.add_argument("--limit", type=int, default=0, help="Cap, for debugging")
    a = ap.parse_args()

    langs = set(a.langs) if a.langs else None
    items, skipped = collect(a.conditions, langs)
    if a.only_ids:
        keep = set()
        for line in open(a.only_ids, encoding="utf-8"):
            r = json.loads(line)
            if r.get("lang") is not None and r.get("item_id") is not None:
                keep.add((r["lang"], str(r["item_id"])))
        before = len(items)
        items = {k: v for k, v in items.items() if k in keep}
        print(f"[cache] --only-ids: {before} -> {len(items)} items")
        if not items:
            raise SystemExit("[abort] 0 items overlap with --only-ids.")
    if a.limit:
        items = dict(list(items.items())[:a.limit])
    print(f"[cache] {len(items)} items, {len(({k[0] for k in items}))} languages")
    for why, n in skipped.items():
        print(f"  dropped {n}: {why}")
    if not items:
        raise SystemExit("[abort] No items. Check --conditions and --langs.")

    n_sent = sum(len(v["chosen"]) + len(v["rejected"]) for v in items.values())
    print(f"[cache] {n_sent} sentences to translate ({len(items)*2} responses)")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1024, temperature=0.0)

    sents_of = {}
    need = {}
    for key, v in items.items():
        for side in ("chosen", "rejected"):
            ks = (key, side)
            sents_of[ks] = v[side]
            need[ks] = list(range(len(v[side])))

    got = defaultdict(dict)
    log, all_samples = [], []
    for stage, chunk in (("stage 1", a.chunk), ("stage 2", 4), ("stage 3", 1)):
        if not need:
            break
        filled, extra = translate_pass(llm, tok, sp, need, sents_of, chunk,
                                       stage, log)
        for ks, d in filled.items():
            got[ks].update(d)
        all_samples.extend(extra.get("samples", []))
        need = {ks: [j for j in idxs if j not in got[ks]]
                for ks, idxs in need.items()}
        need = {ks: idxs for ks, idxs in need.items() if idxs}

    # Retranslation share: the share of sentences stage 1 could not fill and that
    # therefore went down to the lower stages
    total_sents = sum(len(v) for v in sents_of.values())
    first = log[0]["sentences_filled"] if log else 0
    redone = total_sents - first

    n_ok = n_bad = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for ks, sents in sents_of.items():
            d = got.get(ks, {})
            if len(d) != len(sents):
                n_bad += 1
                continue
            n_ok += 1
            key, side = ks
            f.write(json.dumps({
                "lang": key[0], "item_id": key[1], "side": side,
                "n_sents": len(sents), "target_sents": sents,
                "english_sents": [d[j] for j in range(len(sents))],
                "chunk": a.chunk,
                "translator": os.path.basename(a.translator.rstrip("/")),
            }, ensure_ascii=False) + "\n")

    rep = {"responses_expected": len(sents_of), "responses_saved": n_ok,
           "responses_lost": n_bad, "sentences_total": total_sents,
           "sentences_retranslated": redone,
           "retranslated_share": round(redone / total_sents, 4) if total_sents else 0,
           "loss_share": round(n_bad / len(sents_of), 4) if sents_of else 0,
           "stages": log}
    json.dump(rep, open(str(a.out) + ".report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if all_samples:
        json.dump(all_samples, open(str(a.out) + ".failures.json", "w",
                                    encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[cache] retranslated sentences {redone}/{total_sents} = "
          f"{redone/max(total_sents,1):.1%}")
    print(f"[cache] saved {n_ok} responses, dropped {n_bad} responses -> {a.out}")
    if n_ok == 0:
        raise SystemExit("[abort] 0 responses saved. Check translation output parsing.")
    rate = n_bad / (n_ok + n_bad)
    # Criterion: final loss at most 2%. Above that we do not assemble -- if
    # more of the long responses drop out, the item composition changes and the 40%
    # comparison becomes meaningless.
    if rate > 0.02:
        raise SystemExit(f"[abort] final loss {rate:.1%} > 2%. Not assembling. "
                         f"{a.out}.failures.json has the finish_reason; look there.")
    print(f"[cache] final loss {rate:.2%} -- passed the 2% bound.")


if __name__ == "__main__":
    main()
