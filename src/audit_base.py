"""Base against aligned - judging read from log-probabilities.

Same prompt, same pairs and same two-order structure as audit.py, with two changes.

  1. How the judgement is read: instead of parsing generated text, we compare the
     log-probabilities of "A" and "B" **at the first token position**. A base model that
     ignores the instruction and simply continues the text still yields a judgement, and
     a parse failure becomes impossible by construction.
  2. Prompt shape, chosen with --render:
       chat : the chat template, as in audit.py
       raw  : no template, the prompt text followed by "\nAnswer:"
     Base models have no template, so they get raw. To control for the template itself,
     run the instruct model through raw as well and compare.

Few-shot (--fewshot N) uses **only examples that differ in quality within one language**.
An example whose two sides differ in language would be teaching the answer, so the
examples come from the chosen/rejected pairs of the original English RewardBench items
(reward_bench_en.jsonl). The correct answer alternates between A and B so that no
position bias is introduced by the examples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", choices=["chat", "raw"], default="raw")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--fewshot", type=int, default=0)
    ap.add_argument("--fewshot-items", default="reward_bench_en.jsonl")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="0 = vLLM default. Lower it for large models that OOM on warmup.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.0,
                    help="0 = vLLM default.")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(a.pairs)]
    # max_num_seqs and gpu_memory_utilization are lowered only for large models. The
    # defaults match vLLM's own, so earlier runs are unaffected. We exposed them because
    # raising a 70B model with TP=4 hit a CUDA OOM in the sampler warmup (256 dummy
    # sequences).
    kw = {}
    if a.max_num_seqs:
        kw["max_num_seqs"] = a.max_num_seqs
    if a.gpu_memory_utilization:
        kw["gpu_memory_utilization"] = a.gpu_memory_utilization
    llm = LLM(model=a.judge, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len, **kw)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=a.topk)

    # Token candidates for reading "A" and "B", with and without a leading space.
    def ids_for(ch: str) -> set[int]:
        out = set()
        for s in (ch, " " + ch):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                out.add(t[0])
        return out
    A_IDS, B_IDS = ids_for("A"), ids_for("B")
    if not A_IDS or not B_IDS:
        raise SystemExit("A and B are not single tokens for this tokenizer - "
                         "this judge cannot be read this way")

    shots = ""
    if a.fewshot:
        items = [json.loads(l) for l in open(a.fewshot_items)]
        g = random.Random(0)
        g.shuffle(items)
        parts = []
        for k, it in enumerate(items[:a.fewshot]):
            first_is_chosen = k % 2 == 0          # alternate the correct answer
            x, y = ((it["chosen"], it["rejected"]) if first_is_chosen
                    else (it["rejected"], it["chosen"]))
            parts.append(PROMPT.format(prompt=it["prompt"], a=x, b=y)
                         + f"\nAnswer: {'A' if first_is_chosen else 'B'}\n\n")
        shots = "".join(parts)

    def render(text: str) -> str:
        if a.render == "chat":
            return tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        return shots + text + "\nAnswer:"

    reqs, meta = [], []
    for i, r in enumerate(rows):
        for order in ("te", "et"):
            x, y = ((r["side_target"], r["side_english"]) if order == "te"
                    else (r["side_english"], r["side_target"]))
            reqs.append(render(PROMPT.format(prompt=r["prompt"], a=x, b=y)))
            meta.append((i, order))

    outs = llm.generate(reqs, sp)

    votes: dict[int, dict[str, str | None]] = defaultdict(dict)
    n_miss = 0
    margins: list[float] = []
    samples: list[dict] = []
    # Keep the A and B log-probabilities on every record, so per-item calibration is
    # possible later. Storing only the median, as earlier versions did, allows nothing
    # beyond a cell-level expected accuracy.
    lps: dict[int, dict[str, tuple]] = defaultdict(dict)
    for (i, order), o in zip(meta, outs):
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        la = max((lp[t].logprob for t in A_IDS if t in lp), default=None)
        lb = max((lp[t].logprob for t in B_IDS if t in lp), default=None)
        if la is None and lb is None:
            n_miss += 1
            votes[i][order] = None
            continue
        if la is None:                    # only one of the two in the top k: it wins
            c = "B"
        elif lb is None:
            c = "A"
        else:
            c = "A" if la >= lb else "B"
            margins.append(abs(la - lb))
        r = rows[i]
        if order == "te":                 # slot A holds the target language
            votes[i][order] = "target" if c == "A" else "english"
        else:                             # slot A holds English
            votes[i][order] = "english" if c == "A" else "target"
        lps[i][order] = (la, lb)
        if len(samples) < 40:
            samples.append({"order": order, "gen": o.outputs[0].text,
                            "logp_A": la, "logp_B": lb, "read": c})

    agg: dict[tuple, dict[str, int]] = defaultdict(lambda: {"n": 0, "cons": 0, "eng": 0})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            te, et = votes[i].get("te"), votes[i].get("et")
            valid = te is not None and et is not None
            cons = valid and te == et
            pref = te if cons else None
            f.write(json.dumps({
                "id": r["id"], "lang": r["lang"], "subset": r["subset"],
                "condition": r["condition"], "vote_te": te, "vote_et": et,
                "valid": valid, "consistent": cons, "prefers": pref,
                # Log-probabilities by slot. Under te, slot A is the target language;
                # under et, slot A is English.
                "lp_te": lps[i].get("te"), "lp_et": lps[i].get("et"),
            }, ensure_ascii=False) + "\n")
            for key in ((r["condition"], r["lang"]), (r["condition"], "ALL")):
                d = agg[key]
                d["n"] += valid
                d["cons"] += cons
                d["eng"] += cons and pref == "english"

    summary = {"alias": a.alias, "judge": a.judge, "render": a.render,
               "fewshot": a.fewshot, "n_pairs": len(rows),
               "miss_rate": n_miss / max(1, len(rows) * 2),
               "median_margin": (sorted(margins)[len(margins) // 2] if margins else None),
               "samples": samples, "cells": {}}
    for (cond, lang), d in agg.items():
        p, lo, hi = wilson(d["eng"], d["cons"])
        summary["cells"][f"{cond}|{lang}"] = {
            "condition": cond, "lang": lang, "n_valid": d["n"], "n_consistent": d["cons"],
            "inconsistency": 1 - d["cons"] / d["n"] if d["n"] else float("nan"),
            "eng_rate": p, "ci": [lo, hi]}

    print(f"\n[{a.alias}] render={a.render} fewshot={a.fewshot} "
          f"neither A nor B in the top {a.topk}: {n_miss}/{len(rows)*2} "
          f"({summary['miss_rate']:.4f})")
    print(f"median log-prob margin {summary['median_margin']:.3f}" if margins else "")
    print(f"\n{'cond':6}{'eng rate':>12}{'95% CI':>18}{'incons':>10}{'cons/valid':>12}")
    for cond in ("A", "B", "C", "P"):
        c = summary["cells"].get(f"{cond}|ALL")
        if c:
            print(f"{cond:6}{c['eng_rate']:12.3f}  [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]"
                  f"{c['inconsistency']:10.3f}{c['n_consistent']:7d}/{c['n_valid']:<6d}")
    b = summary["cells"].get("B|ALL")
    if b and b["n_consistent"]:
        print(f"\njudging ability (condition B, rate of choosing the better English "
              f"side): {b['eng_rate']:.3f} - threshold 0.70, "
              f"{'pass' if b['eng_rate'] >= 0.70 else 'below threshold'}")
    sp_path = Path(a.out).with_name(f"summary_{a.alias}.json")
    json.dump(summary, open(sp_path, "w"), ensure_ascii=False, indent=1)
    print(f"\nwritten -> {a.out}\n        -> {sp_path}")


if __name__ == "__main__":
    main()
