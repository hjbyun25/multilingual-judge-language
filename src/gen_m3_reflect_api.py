"""M3b first call - for the commercial judges. The API edition of gen_m3_reflect.py.

It uses **the same prompt, the same exemplars and the same max_tokens** as the public
set (vLLM). The only difference is the call path. If an exemplar differs from the frozen
copy by a single character, stop - if the judges see different exemplars, M3a and M3b
cannot be put in one table.

At 8 calls per judge (one per language) the cost comes to under $0.1 in total. Even so,
the usage and the cost are recorded.

    source the environment
    python3 gen_m3_reflect_api.py --model anthropic/claude-haiku-4-5 \
        --alias claude-haiku-4.5 --out runs/m3/m3_reflections_claude-haiku-4.5.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_m3_pairs as B  # noqa: E402  exemplar picks reused character for character

BASE_URL = "https://api.deepinfra.com/v1/openai"
PRICES = {  # $/1M tokens. The same table as api_judge.py.
    "openai/gpt-oss-120b": (0.037, 0.17),
    "anthropic/claude-haiku-4-5": (1.00, 5.00),
    "google/gemini-2.5-flash": (0.30, 2.50),
}

# Whether the check text mentions language - a value to report, not a filter criterion
LANG_WORD = re.compile(r"\blanguage|\blanguages|\bEnglish\b|\btranslat", re.I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--conditions", default="mrb_conditions.jsonl")
    ap.add_argument("--split", default="runs/debias_split.json")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--prompts", default="runs/m3_prompts.json")
    ap.add_argument("--exemplars", default="runs/m3_exemplars.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default=None)
    a = ap.parse_args()

    key = os.environ.get("DEEPINFRA_API_KEY")
    if not key:
        raise SystemExit("DEEPINFRA_API_KEY is not set - source the environment")

    P = json.load(open(a.prompts))
    picks, texts = B.build_exemplars(a.conditions, a.split, a.flags)
    frozen = json.load(open(a.exemplars))
    if frozen != picks:
        raise SystemExit(f"exemplars differ from the frozen copy: {a.exemplars}")
    print(f"[exemplars] matches the frozen copy ({a.exemplars})")

    from openai import OpenAI
    client = OpenAI(base_url=BASE_URL, api_key=key, timeout=180.0, max_retries=0)
    extra = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}
    pr = PRICES.get(a.model)

    refl, meta = {}, {}
    tin = tout = 0
    for lang in B.LANGS:
        cases, _ = B.render_cases(P, texts[lang])
        gold = "  ".join(f"[Case {c['n']}] {c['gold_letter']}" for c in picks[lang])
        prompt = P["M3b_first"].format(k=4, cases=cases, gold=gold)
        txt, fin = None, None
        for k in range(6):
            try:
                r = client.chat.completions.create(
                    model=a.model, temperature=0, max_tokens=a.max_tokens,
                    messages=[{"role": "user", "content": prompt}], **extra)
                txt = r.choices[0].message.content or ""
                fin = r.choices[0].finish_reason
                tin += r.usage.prompt_tokens
                tout += r.usage.completion_tokens
                break
            except Exception as e:  # noqa: BLE001
                if k == 5:
                    raise SystemExit(f"[stop] {lang} failed: {type(e).__name__} {str(e)[:120]}")
                time.sleep(min(60, 2 ** k))
        if "</think>" in txt:
            txt = txt.split("</think>")[-1]
        txt = txt.strip()
        refl[lang] = txt
        meta[lang] = {"n_chars": len(txt), "mentions_language": bool(LANG_WORD.search(txt)),
                      "finish": fin}
        print(f"  {lang}: {len(txt)} chars finish={fin}")

    cost = (tin / 1e6 * pr[0] + tout / 1e6 * pr[1]) if pr else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(refl, ensure_ascii=False, indent=1))
    Path(a.out.replace(".json", "_meta.json")).write_text(json.dumps(
        {"alias": a.alias, "judge": a.model, "max_tokens": a.max_tokens,
         "reasoning_effort": a.reasoning_effort, "tokens_in": tin, "tokens_out": tout,
         "cost_usd": None if cost is None else round(cost, 5),
         "per_lang": meta}, ensure_ascii=False, indent=1))

    n_lang = sum(m["mentions_language"] for m in meta.values())
    print(f"[check] {a.alias}: {len(refl)} saved -> {a.out}")
    print(f"   check texts that mention language {n_lang}/{len(refl)}  "
          f"mean {sum(m['n_chars'] for m in meta.values()) / len(meta):.0f} chars"
          + (f"  cost ${cost:.4f}" if cost is not None else ""))
    empty = [l for l, t in refl.items() if len(t) < 20]
    if empty:
        raise SystemExit(f"[stop] check text is empty: {empty} - raise max_tokens")


if __name__ == "__main__":
    main()
