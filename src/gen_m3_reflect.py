"""M3b first call: one self-check note per (judge, language).

The first call sees only the four exemplars, never the pair under test. Generating one
per item would regenerate near-identical text 778 times; 8 languages x 1 = 8 calls/judge.

Every note is stored verbatim. Whether the model mentions language unprompted is itself
a result: if it does, M3b is in effect the instruction of Sec. 5.2 (already ineffective);
if it does not, the note is a pure accuracy reflection.

An earlier M3 run requested the note under --max-tokens 8 and validity collapsed
(0.082 / 0.154 / 0.318). Here the note is obtained separately with 256 tokens, and the
second call is a single letter under 4 tokens, identical in form to M0' and M3a.

    python gen_m3_reflect.py --judge /path/Qwen2.5-32B-Instruct \
        --alias qwen2.5-32b --out runs/m3_reflections_qwen2.5-32b.json --tp 2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_m3_pairs as B  # noqa: E402  reuse the exemplar selection verbatim

# Does the note mention language? Reported as a result, never used to filter.
LANG_WORD = re.compile(r"\blanguage|\blanguages|\bEnglish\b|\btranslat", re.I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--conditions", default="runs/mrb_conditions.jsonl")
    ap.add_argument("--split", default="runs/debias_split.json")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--prompts", default="runs/m3_prompts.json")
    ap.add_argument("--exemplars", default="runs/m3_exemplars.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    P = json.load(open(a.prompts))
    picks, texts = B.build_exemplars(a.conditions, a.split, a.flags)

    # Verify the exemplars match the frozen file byte for byte; abort if not, because
    # judges seeing different exemplars cannot be compared across M3a and M3b.
    frozen = json.load(open(a.exemplars))
    if frozen != picks:
        raise SystemExit(f"exemplars differ from the frozen file: {a.exemplars}")
    print(f"[exemplars] identical to the frozen file ({a.exemplars})")

    prompts, langs = [], []
    for lang in B.LANGS:
        cases, _ = B.render_cases(P, texts[lang])
        gold = "  ".join(f"[Case {c['n']}] {c['gold_letter']}" for c in picks[lang])
        prompts.append(P["M3b_first"].format(k=4, cases=cases, gold=gold))
        langs.append(lang)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.judge, trust_remote_code=True)
    reqs = [tok.apply_chat_template([{"role": "user", "content": p}],
                                    tokenize=False, add_generation_prompt=True)
            for p in prompts]
    llm = LLM(model=a.judge, tensor_parallel_size=a.tp, trust_remote_code=True,
              max_model_len=a.max_model_len, dtype="auto")
    outs = llm.generate(reqs, SamplingParams(max_tokens=a.max_tokens, temperature=0.0))

    refl, meta = {}, {}
    for lang, o in zip(langs, outs):
        t = o.outputs[0].text
        if "</think>" in t:
            t = t.split("</think>")[-1]
        t = t.strip()
        refl[lang] = t
        meta[lang] = {"n_chars": len(t), "mentions_language": bool(LANG_WORD.search(t)),
                      "finish": o.outputs[0].finish_reason}

    Path(a.out).write_text(json.dumps(refl, ensure_ascii=False, indent=1))
    Path(a.out.replace(".json", "_meta.json")).write_text(
        json.dumps({"alias": a.alias, "judge": a.judge, "max_tokens": a.max_tokens,
                    "per_lang": meta}, ensure_ascii=False, indent=1))

    n_lang = sum(m["mentions_language"] for m in meta.values())
    print(f"[notes] {a.alias}: stored {len(refl)} -> {a.out}")
    print(f"   notes mentioning language: {n_lang}/{len(refl)}  "
          f"mean {sum(m['n_chars'] for m in meta.values()) / len(meta):.0f} chars")
    empty = [l for l, t in refl.items() if len(t) < 20]
    if empty:
        raise SystemExit(f"[abort] empty notes: {empty} - raise max_tokens")


if __name__ == "__main__":
    main()
