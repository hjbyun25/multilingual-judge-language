"""Judging with a per-pair prompt template - conditions A/B/C/P, 22 languages, both
orders.

Identical to audit.py except that the prompt frame is read from each pair's own
`template` field rather than being fixed in this file. That is what lets the
judging-instruction language experiment vary the frame while everything else - pairs,
order swap, filter, decoding - stays where it was.

Input:  the output of gen_conditions.py, with an added `template` field per pair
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
- Reasoning models cannot be told not to reason, so at max_tokens 8 no A or B ever
  appears. We read what follows `</think>` and discard the answer as None when the
  reasoning did not finish. An A or B that happens to occur inside truncated reasoning
  text is noise, not a judgement.
- For the Qwen3 family, reasoning is switched off through the chat template's
  enable_thinking=False.
- Models with a large native context die while allocating the KV cache unless
  --max-model-len is given.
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


# The answer-label table is the one in api_judge.py, imported rather than copied. The
# moment two files each keep their own table they drift: gen_cross and translate_gate held
# separate ISO tables, and a whole Turkish run had to be thrown away.
try:
    from api_judge import EXTRA_LABELS
except Exception:                      # running this file on its own from the archive
    EXTRA_LABELS = {}


def parse_choice(text: str, lang: str | None = None,
                 extra: bool = False) -> str | None:
    """Latin A/B first; with extra=True the language's own letters are read as well."""
    t = (text or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    elif "<think>" in t:
        return None
    m = re.search(r"\b([AB])\b", t[:80])
    if m:
        return m.group(1)
    if extra and lang:
        pair = EXTRA_LABELS.get(str(lang).split("_")[0])
        if pair:
            head = t[:80]
            pos = []
            for label, cands in zip(("A", "B"), pair):
                hits = [head.find(c) for c in cands if head.find(c) >= 0]
                if hits:
                    pos.append((min(hits), label))
            if pos:
                return min(pos)[1]
    return None


def _parse_choice_orig(text: str) -> str | None:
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
                         "matches that of the judges that do not reason. It changes "
                         "output verbosity materially, so an arm run with it is not "
                         "comparable to one run without it")
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="caps the KV cache for models with a large native context")
    ap.add_argument("--limit", type=int, default=0, help="cap, for debugging only")
    ap.add_argument("--save-raw", action="store_true",
                    help="keep the raw reply in the record. Without it you have to rerun "
                         "the same job just to diagnose a failure.")
    ap.add_argument("--extra-labels", action="store_true",
                    help="also read the target language's own letters as A/B "
                         "(api_judge.EXTRA_LABELS). Off by default, which is what earlier "
                         "runs did. The narrow parser's answer is always recorded "
                         "alongside, as narrow_*.")
    ap.add_argument("--shard", default=None,
                    help="in the form I/N: split the pairs N ways and judge only the "
                         "I-th part. Used to spread a slow judge over several GPUs. "
                         "Merge the parts with merge_shards.py")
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
            t = r.get("template")
            if not t:
                raise SystemExit("this pair has no `template` field: "
                                 + str(r.get("id")))
            reqs.append(render(t.format(prompt=r["prompt"], a=a, b=b)))
            meta.append((i, order))

    outs = llm.generate(reqs, sp)

    votes: dict[int, dict[str, str | None]] = defaultdict(dict)
    narrow: dict[int, dict[str, str | None]] = defaultdict(dict)
    raws: dict[int, dict[str, str]] = defaultdict(dict)
    n_unparsed = 0
    n_truncated = 0
    # Sample **per language**. Under a global cap the languages early in the file take
    # every slot and the language you actually need ends up with none: that happened, and
    # left us judging Greek from Arabic samples. Parse failures are kept first.
    raw_samples: dict[str, list] = defaultdict(list)
    for (i, order), o in zip(meta, outs):
        text = o.outputs[0].text
        lang = rows[i].get("lang")
        n_truncated += o.outputs[0].finish_reason == "length"
        c = parse_choice(text, lang, args.extra_labels)
        nc = parse_choice(text, None, False)
        bucket = raw_samples[str(lang)]
        if (c is None or nc is None or len(bucket) < 5) and len(bucket) < 20:
            bucket.append({"order": order, "text": text[:200],
                           "n_tokens": len(o.outputs[0].token_ids),
                           "finish": o.outputs[0].finish_reason,
                           "wide": c, "narrow": nc})
        if args.save_raw:
            raws[i][order] = text[:200]
        for store, ch in ((votes, c), (narrow, nc)):
            if ch is None:
                store[i][order] = None
            elif order == "te":
                store[i][order] = "english" if ch == "B" else "target"
            else:
                store[i][order] = "english" if ch == "A" else "target"
        n_unparsed += c is None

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
            nt, ne = narrow[i].get("te"), narrow[i].get("et")
            nvalid = nt is not None and ne is not None
            ncons = nvalid and nt == ne
            rec = {"id": r["id"], "lang": r["lang"], "subset": r["subset"],
                   "condition": r["condition"], "vote_te": te, "vote_et": et,
                   "valid": valid, "consistent": cons, "prefers": pref,
                   "narrow_valid": nvalid, "narrow_consistent": ncons,
                   "narrow_prefers": nt if ncons else None}
            if args.save_raw:
                rec["raw"] = raws[i]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
               "n_pairs": len(rows),
               "raw_samples": {k: v for k, v in raw_samples.items()},
               "cells": {}}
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
    print(f"\n{'cond':5} {'eng rate':>11} {'95% CI':>18} {'incons':>9} "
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
