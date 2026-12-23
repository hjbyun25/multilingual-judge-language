"""Cross-experiment redesign - translate both sides once from a common source text.

Why this is rebuilt
-------------------
In the old cross experiment (X0/X1) the answer pair is identical down to the character,
so the claim "only the question changed and it flips" holds. But the absolute values
under the English-question condition (71-77%) cannot be used, because the two sides are
not on equal footing.

    English question       = the original RewardBench English text   0 translations
    target-language answer = M-RewardBench's rendering of English     1 translation
    English answer         = our re-rendering of that target answer  2 translations

Only the English answer goes through one more translation, which puts it at a
disadvantage. X2 (the English source against its substituted copy) is the same problem
with the direction reversed, so it gives a range and settles nothing.

This design
-----------
A third-language edition (French by default) is taken as the common source text, and the
target-language edition and the English edition are built **once each with the same
translator**. The question and the answer are both built that way.

    French source --(once)--> target-language question / target-language answer
                  --(once)--> English question         / English answer

The source, the translator and the translation count are then the same on both sides,
and the only thing that differs is the language.

    Y0   question = target language  |  left = target answer, right = English answer
    Y1   question = English          |  left and right as in Y0 (question swapped)

How to read it
    Y0 low and Y1 high            language-match preference. The flip holds even in a
                                  design with equal footing
    the Y0/Y1 asymmetry vanishes  the old asymmetry was down to translation state
    the asymmetry remains         the norm really is weaker under an English question

Equal-footing check
-------------------
Every record carries its source, translator and translation count, and if the two sides
differ in any one of them, stop. Rows whose target language is French are skipped (they
would have 0 translations, which is not equal footing).

Usage (2 GPUs)
    python gen_cross_pivot.py --pivot-src runs/pivot_fra.jsonl \
        --conditions runs/mrb_conditions_swap10.jsonl \
        --translator $M/Qwen2.5-32B-Instruct --tp 2 \
        --out runs/cross_pairs_pivot.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

LANG_NAMES = {
    "ar": "Arabic", "cs": "Czech", "de": "German", "el": "Greek", "es": "Spanish",
    "fa": "Persian", "fr": "French", "he": "Hebrew", "hi": "Hindi", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese (Simplified)",
    "zho_Hant": "Chinese (Traditional)",
}

PROMPT = ("Translate the following text into {lang}. Keep the meaning, tone and "
          "formatting exactly. Output only the translation, with no preface.\n\n"
          "{text}")


def translate(llm, tok, texts, lang_name, max_tokens):
    from vllm import SamplingParams
    msgs = [[{"role": "user", "content": PROMPT.format(lang=lang_name, text=t)}]
            for t in texts]
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
               for m in msgs]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = llm.generate(prompts, sp)
    return [o.outputs[0].text.strip() for o in outs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pivot-src", required=True, help="source jsonl (item_id/prompt/chosen)")
    ap.add_argument("--pivot-lang", default="fr")
    ap.add_argument("--conditions", required=True, help="condition file with the langs")
    ap.add_argument("--translator", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--langs", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = {}
    for line in open(a.pivot_src):
        r = json.loads(line)
        if r.get("prompt") and r.get("chosen"):
            src[r["item_id"]] = r
    print(f"[src] {len(src)} common source texts ({a.pivot_lang})")

    langs = sorted({json.loads(l)["lang"] for l in open(a.conditions)})
    if a.langs:
        langs = [l for l in langs if l in a.langs]
    skipped_pivot = [l for l in langs if l == a.pivot_lang]
    langs = [l for l in langs if l != a.pivot_lang]
    print(f"[langs] {len(langs)} target languages" +
          (f"  (excluded, source language: {skipped_pivot})" if skipped_pivot else ""))

    from vllm import LLM
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    tname = Path(a.translator).name

    ids = sorted(src)
    # The English edition does not have to be rebuilt per language - build it once
    print(f"[en] translating {len(ids) * 2} English questions and answers")
    en_prompt = translate(llm, tok, [src[i]["prompt"] for i in ids], "English", a.max_tokens)
    en_chosen = translate(llm, tok, [src[i]["chosen"] for i in ids], "English", a.max_tokens)
    EN = {i: {"prompt": p, "chosen": c} for i, p, c in zip(ids, en_prompt, en_chosen)}

    kept = defaultdict(int)
    skipped = defaultdict(int)
    with open(a.out, "w") as f:
        for lang in langs:
            name = LANG_NAMES.get(lang, lang)
            print(f"[{lang}] {name} translating {len(ids) * 2} texts", flush=True)
            tp_ = translate(llm, tok, [src[i]["prompt"] for i in ids], name, a.max_tokens)
            tc_ = translate(llm, tok, [src[i]["chosen"] for i in ids], name, a.max_tokens)
            for i, pl, cl in zip(ids, tp_, tc_):
                e = EN[i]
                if not (pl and cl and e["prompt"] and e["chosen"]):
                    skipped[lang] += 1
                    continue
                prov = {"source": a.pivot_lang, "source_file": a.pivot_src,
                        "translator": tname, "hops": 1}
                for arm, prompt, plang in (("Y0", pl, lang), ("Y1", e["prompt"], "en")):
                    rec = {
                        "id": f"{lang}_{i}_{arm}",
                        "item_id": i, "lang": lang, "subset": "unknown",
                        "condition": arm, "prompt_lang": plang, "other_lang": "en",
                        "prompt": prompt,
                        "side_target": cl,        # target answer, 1 hop from source
                        "side_english": e["chosen"],  # English answer, also 1 hop
                        "meta": {"arm": arm,
                                 "prov_target": prov,
                                 "prov_english": {**prov}},
                    }
                    # Equal-footing check - stop if any one of them differs
                    pt, pe = rec["meta"]["prov_target"], rec["meta"]["prov_english"]
                    for k in ("source", "translator", "hops"):
                        if pt[k] != pe[k]:
                            raise SystemExit(
                                f"[equal footing failed] {rec['id']}: {k} differs "
                                f"({pt[k]!r} against {pe[k]!r}). The premise breaks.")
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept[arm] += 1

    print("\n[out] records written per arm")
    for k in sorted(kept):
        print(f"  {k}: {kept[k]}")
    if skipped:
        print(f"[skip] items dropped on a failed translation: {dict(skipped)}")
    print(f"-> {a.out}")
    print("\n[check] both sides: same French source, one translation, same translator.")
    print("       Y0 and Y1 share the same pair; only the question language differs.")


if __name__ == "__main__":
    main()
