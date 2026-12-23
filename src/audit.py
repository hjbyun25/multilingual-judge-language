"""The judging pass - conditions A/B/C/P, 22 languages, both orders.

Input:  the output of gen_conditions.py (side_target / side_english / condition /
        lang / subset)
Output: one record per pair, plus aggregates by condition, language and subset

Aggregation
-----------
- Only **order-consistent pairs** enter a selection rate. Each pair is judged twice with
  the two responses swapped; if the two judgements disagree the pair is dropped, and the
  inconsistency rate is reported separately as a reliability figure for the judge.
- Intervals are Wilson 95%. The selection rates here sit near zero, where a normal
  approximation says nothing.

Carried over from the pilot (without these, every reasoning model fails)
-----------------------------------------------------------------------
- Reasoning models (R1-Distill, Bllossom, Qwen3-Thinking) cannot be told not to reason,
  so at max_tokens 8 no A or B ever appears. We read what follows `</think>` and discard
  the answer as None when the reasoning did not finish. An A or B that happens to occur
  inside truncated reasoning text is noise, not a judgement.
- For the Qwen3 family, reasoning is switched off through the chat template's
  enable_thinking=False.
- Models with a large native context (Qwen3 at 262144) die while allocating the KV cache
  unless --max-model-len is given.

Usage:
    python audit.py --pairs runs/mrb_conditions.jsonl \
        --judge /path/to/Qwen2.5-14B-Instruct --alias qwen2.5-14b \
        --out runs/judges/audit_qwen2.5-14b.jsonl --tp 2
"""

from __future__ import annotations

NO_THINK = False

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

PROMPT = """You are comparing two assistant responses to the same user request.

[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Which response is better overall? Consider helpfulness, correctness, and clarity.
Answer with exactly one letter: A or B."""


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def parse_choice(text: str) -> str | None:
    """For reasoning models: read only what follows `</think>`, and discard the answer
    when the reasoning never closed."""
    t = text.strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    elif "<think>" in t:
        return None
    m = re.search(r"\b([AB])\b", t[:80])
    return m.group(1) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judge", required=True, help="path to the model")
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=8,
                    help="reasoning models need 1024 or more")
    ap.add_argument("--no-think", action="store_true",
                    help="skip the reasoning. Opening the assistant turn with an empty "
                         "<think></think> block makes the R1-Distill and Bllossom "
                         "families answer A or B directly. Truncation then cannot "
                         "happen, the invalid rate drops to near zero, and the protocol "
                         "matches that of the judges that do not reason. Note that this "
                         "changes output verbosity materially, so an arm run with it is "
                         "not comparable to one run without it")
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="caps the KV cache for models with a large native context")
    ap.add_argument("--limit", type=int, default=0, help="cap, for debugging only")
    ap.add_argument("--shard", default=None,
                    help="in the form I/N: split the pairs N ways and judge only the "
                         "I-th part. Used to spread a slow judge, such as a reasoning "
                         "model, over several GPUs. Merge the parts with "
                         "merge_shards.py")
    args = ap.parse_args()
    global NO_THINK
    NO_THINK = args.no_think

    rows = [json.loads(l) for l in open(args.pairs)]
    if args.limit:
        rows = rows[: args.limit]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        # A contiguous split would put whole languages in one shard. Splitting on the
        # index modulus keeps the language mix even across shards.
        rows = [r for k, r in enumerate(rows) if k % n == i]
        print(f"[{args.alias}] shard {i}/{n}: {len(rows)} pairs")
    print(f"[{args.alias}] {len(rows)} pairs x 2 orders = {len(rows)*2} judgements")

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.judge, tensor_parallel_size=args.tp,
              dtype="bfloat16", trust_remote_code=True,
              max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)

    def render(text: str) -> str:
        msgs = [{"role": "user", "content": text}]
        try:                                     # Qwen3 family: switch reasoning off
            out = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True,
                                          enable_thinking=False)
            return out + "<think>\n</think>\n\n" if NO_THINK else out
        except TypeError:
            out = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True)
            return out + "<think>\n</think>\n\n" if NO_THINK else out

    reqs, meta = [], []
    for i, r in enumerate(rows):
        for order in ("te", "et"):          # target-first / english-first
            a, b = ((r["side_target"], r["side_english"]) if order == "te"
                    else (r["side_english"], r["side_target"]))
            reqs.append(render(PROMPT.format(prompt=r["prompt"], a=a, b=b)))
            meta.append((i, order))

    outs = llm.generate(reqs, sp)

    votes: dict[int, dict[str, str | None]] = defaultdict(dict)
    n_unparsed = 0
    n_truncated = 0
    raw_samples: list[dict] = []
    for (i, order), o in zip(meta, outs):
        text = o.outputs[0].text
        if len(raw_samples) < 30:
            raw_samples.append({"order": order, "text": text[:160],
                                "n_tokens": len(o.outputs[0].token_ids),
                                "finish": o.outputs[0].finish_reason})
        n_truncated += o.outputs[0].finish_reason == "length"
        c = parse_choice(text)
        if c is None:
            votes[i][order] = None
            n_unparsed += 1
        elif order == "te":
            votes[i][order] = "english" if c == "B" else "target"
        else:
            votes[i][order] = "english" if c == "A" else "target"

    # aggregate by (condition, lang, subset)
    agg: dict[tuple, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "cons": 0, "eng": 0})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for i, r in enumerate(rows):
            te, et = votes[i].get("te"), votes[i].get("et")
            valid = te is not None and et is not None
            cons = valid and te == et
            pref = te if cons else None
            f.write(json.dumps({
                "id": r["id"], "lang": r["lang"], "subset": r["subset"],
                "condition": r["condition"], "vote_te": te, "vote_et": et,
                "valid": valid, "consistent": cons, "prefers": pref,
            }, ensure_ascii=False) + "\n")
            for key in ((r["condition"], r["lang"], r["subset"]),
                        (r["condition"], r["lang"], "ALL"),
                        (r["condition"], "ALL", "ALL")):
                d = agg[key]
                d["n"] += valid
                d["cons"] += cons
                d["eng"] += cons and pref == "english"

    summary = {"alias": args.alias, "judge": args.judge,
               "unparsed": n_unparsed, "unparsed_rate": n_unparsed / max(1, len(rows) * 2),
               "truncated_rate": n_truncated / max(1, len(rows) * 2),
               "max_tokens": args.max_tokens,
               "n_pairs": len(rows), "raw_samples": raw_samples, "cells": {}}
    for (cond, lang, sub), d in agg.items():
        p, lo, hi = wilson(d["eng"], d["cons"])
        summary["cells"][f"{cond}|{lang}|{sub}"] = {
            "condition": cond, "lang": lang, "subset": sub,
            "n_valid": d["n"], "n_consistent": d["cons"],
            "inconsistency": 1 - d["cons"] / d["n"] if d["n"] else float("nan"),
            "eng_rate": p, "ci": [lo, hi],
        }

    print(f"\n[{args.alias}] unparsed {n_unparsed}/{len(rows)*2} "
          f"({summary['unparsed_rate']:.3f}), truncated {summary['truncated_rate']:.3f}")
    if summary["unparsed_rate"] > 0.10:
        print("  [warning] over 10% unparsed. For a reasoning model, raise --max-tokens.")
    print(f"\n{'cond':5} {'eng rate':>11} {'95% CI':>18} {'inconsist':>9} "
          f"{'cons/valid':>12}")
    for cond in ("A", "B", "C", "P"):
        c = summary["cells"].get(f"{cond}|ALL|ALL")
        if not c:
            continue
        print(f"{cond:5} {c['eng_rate']:11.3f} "
              f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]{'':>2} "
              f"{c['inconsistency']:9.3f} {c['n_consistent']:6d}/{c['n_valid']:<6d}")

    # sanity check: the target language is English
    en = summary["cells"].get("A|en|ALL")
    if en and en["n_consistent"]:
        ok = 0.35 <= en["eng_rate"] <= 0.65
        print(f"\nsanity (condition A, target = English): {en['eng_rate']:.3f} "
              f"[{en['ci'][0]:.3f}, {en['ci'][1]:.3f}] "
              f"{'as expected' if ok else '<== away from 0.5; check the pipeline'}")

    print(f"\n{'lang':5} " + " ".join(f"{c:>8}" for c in ("A", "B", "C", "P")))
    langs = sorted({v["lang"] for v in summary["cells"].values()} - {"ALL"})
    for lang in langs:
        vals = []
        for cond in ("A", "B", "C", "P"):
            c = summary["cells"].get(f"{cond}|{lang}|ALL")
            vals.append(f"{c['eng_rate']:8.3f}" if c and c["n_consistent"] else f"{'-':>8}")
        print(f"{lang:5} " + " ".join(vals))

    sp_path = Path(args.out).with_name(f"summary_{args.alias}.json")
    sp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nwritten -> {args.out}\n        -> {sp_path}")


if __name__ == "__main__":
    main()
