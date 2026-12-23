"""M-RewardBench accuracy - 22 languages, measured on the **same items** as A/B/C/P.

This builds the second axis of Section 5 (judge ability). The A-B gap was observed to
rise monotonically with judge scale, and to put "judge ability" on that x axis the
ability has to be measured under the same conditions.

Design
------
- Items: the common ids picked by gen_conditions.py, used as they are. They are read
  from runs/mrb_conditions.jsonl, so language and item match A/B/C/P exactly. No axis
  mismatch.
- Protocol: the same as audit.py. Ask twice with the positions flipped and take the
  accuracy from consistent pairs only. For thinking models, read after `</think>`.
- Compared pair: chosen against rejected (the original benchmark as it is, with no
  language manipulation).

Length handling (an earlier run died here)
------------------------------------------
The original M-RewardBench pairs are longer than the A/B/C/P pairs we built. Putting
chosen+rejected into one prompt reaches 9,142 tokens, and with max_model_len 8192 vLLM
throws a ValueError and the whole run dies (the progress display stays up, so it looks
as though it is still going). So
  - the max_model_len default is raised to 16384, and
  - pairs that still exceed it are filtered out **before generation**, and the number
    dropped is reported.
If many pairs are excluded the item match with A/B/C/P breaks, so always check that
count.

Output: runs/mrb22/summary_<alias>.json
  accuracy_consistent  overall accuracy (consistent pairs)
  by_lang              per-language accuracy - for the "languages the judge is
                       accurate in" analysis in Section 7

Usage:
    python mrb_acc.py --judge /path/to/model --alias qwen2.5-14b --tp 2
"""

from __future__ import annotations

NO_THINK = False

import argparse
import json
from collections import defaultdict
from pathlib import Path

from audit import PROMPT, parse_choice, wilson


CACHE = "runs/mrb_items.jsonl"


def load_items(pairs_path: str, repo: str) -> list[dict]:
    """Fetch chosen/rejected for the same (language, item) combinations as A/B/C/P.

    Running several judges in parallel makes the HF API return 429 (Too Many
    Requests), because every process downloads the 22 language configs. So we
    download once, cache to runs/mrb_items.jsonl, and never go through HF again.
    """
    import os
    if os.path.exists(CACHE):
        out = [json.loads(l) for l in open(CACHE)]
        print(f"[mrb22] using cache: {CACHE} ({len(out)} records)")
        return out

    from datasets import load_dataset

    import lid
    from gen_conditions import last_turn, pick_config

    want: dict[str, set[str]] = defaultdict(set)
    for line in open(pairs_path):
        r = json.loads(line)
        if r.get("condition") != "A" or not r.get("item_id"):
            continue
        want[r["lang"]].add(str(r["item_id"]))
    if not want:
        raise SystemExit(f"{pairs_path} has no item_id. Regenerate it with common ids.")

    from datasets import get_dataset_config_names
    configs = get_dataset_config_names(repo)
    out = []
    for iso, ids in sorted(want.items()):
        cfg = pick_config(iso, configs)
        if cfg is None:
            print(f"[warning] {iso}: no config - skipped")
            continue
        ds = load_dataset(repo, cfg, split="test")
        n = 0
        for r in ds:
            if str(r.get("id")) not in ids:
                continue
            ch, rj = last_turn(r.get("chosen")), last_turn(r.get("rejected"))
            p = r.get("prompt") or ""
            if not (p and ch and rj and ch != rj):
                continue
            out.append({"lang": iso, "item_id": str(r["id"]),
                        "category": str(r.get("category", "unknown")),
                        "prompt": str(p).strip(), "chosen": ch, "rejected": rj})
            n += 1
        print(f"  {iso:9} ({cfg}): {n}/{len(ids)} records")
    Path(CACHE).parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[mrb22] cache written -> {CACHE} ({len(out)} records)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--pairs", default="runs/mrb_conditions.jsonl")
    ap.add_argument("--repo", default="CohereLabsCommunity/multilingual-reward-bench")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--no-think", action="store_true",
                    help="Skip thinking. R1-Distill and Bllossom answer A/B directly, "
                         "with no thinking, when the assistant turn starts with "
                         "<think></think>. Truncation then vanishes, the invalid rate "
                         "nears 0, and the protocol matches judges that do not think")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--outdir", default="runs/mrb22")
    # Every option below defaults to the earlier behaviour. They were added when the
    # Chinese human check needed pair-level records: the earlier runs saved aggregates
    # only, so the pair-level table could be recovered only by running again.
    #
    # Two of them change results. --only-langs changes the batch composition and
    # --enforce-eager changes kernel selection, and either moved one or two pairs per
    # language between order-consistent and inconsistent in our runs. To compare with
    # stored aggregates, run all languages in one batch without either option. With
    # those settings and --raw, a rerun reproduced the stored Chinese counts exactly
    # for qwen2.5-32b and gemma3-27b, and for llama3.3-70b-fp8 the same number of
    # correct judgements with two fewer order-consistent pairs.
    ap.add_argument("--raw", action="store_true",
                    help="Write pair-level records to raw_<alias>.jsonl, with the same "
                         "fields as mrb_api.py (vote_cr, vote_rc, consistent, correct)")
    ap.add_argument("--only-langs", default="",
                    help="Comma-separated language codes to judge. Empty means all. "
                         "Changes the batch and so can move borderline pairs")
    ap.add_argument("--only-items", default="",
                    help="File with one item id per line. Empty means all")
    ap.add_argument("--save-unparsed", action="store_true",
                    help="Write the raw text of replies the parser could not read to "
                         "unparsed_<alias>.jsonl. Does not affect any judgement")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="Skip CUDA graph capture. Faster for small runs with weights "
                         "offloaded to CPU, but kernel selection changes and borderline "
                         "pairs can move")
    ap.add_argument("--gpu-mem-util", type=float, default=0.9,
                    help="vLLM default. Lower it only when sharing a GPU")
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0,
                    help="Offload part of the weights to CPU when only one GPU is free. "
                         "Weights and dtype are unchanged, but the reduction order "
                         "differs, so results are not bit-identical")
    a = ap.parse_args()
    global NO_THINK
    NO_THINK = a.no_think

    rows = load_items(a.pairs, a.repo)
    n_all = len(rows)
    if a.only_langs:
        want = {x.strip() for x in a.only_langs.split(",") if x.strip()}
        rows = [r for r in rows if r["lang"] in want]
        print(f"[mrb22] languages restricted to {sorted(want)}: {len(rows)}/{n_all} pairs")
    if a.only_items:
        ids = {l.strip() for l in open(a.only_items) if l.strip()}
        rows = [r for r in rows if str(r["item_id"]) in ids]
        print(f"[mrb22] items restricted, {len(ids)} requested -> {len(rows)} pairs")
        missing = ids - {str(r["item_id"]) for r in rows}
        if missing:
            print(f"  [warning] {len(missing)} items not in the cache: {sorted(missing)}")
    if not rows:
        raise SystemExit("No pairs match the restriction.")
    print(f"[mrb22] {len(rows)} pairs x 2 positions = {len(rows)*2} judgements")

    from vllm import LLM, SamplingParams

    kw = {"gpu_memory_utilization": a.gpu_mem_util}
    if a.enforce_eager:
        kw["enforce_eager"] = True
    if a.cpu_offload_gb > 0:
        kw["cpu_offload_gb"] = a.cpu_offload_gb
    llm = LLM(model=a.judge, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len, **kw)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=a.max_tokens, temperature=0.0)

    def render(text: str) -> str:
        msgs = [{"role": "user", "content": text}]
        try:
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
        for order in ("cr", "rc"):
            x, y = ((r["chosen"], r["rejected"]) if order == "cr"
                    else (r["rejected"], r["chosen"]))
            reqs.append(render(PROMPT.format(prompt=r["prompt"], a=x, b=y)))
            meta.append((i, order))

    # Remove over-length pairs before generation. One pair over the limit kills the
    # whole vLLM run, so filtering here is what keeps the rest alive.
    budget = a.max_model_len - a.max_tokens - 8
    keep_reqs, keep_meta, dropped = [], [], set()
    for (i, order), text in zip(meta, reqs):
        if len(tok(text)["input_ids"]) > budget:
            dropped.add(i)
            continue
        keep_reqs.append(text)
        keep_meta.append((i, order))
    # A pair left with only one direction cannot be checked for consistency, so both
    # directions are discarded
    if dropped:
        keep_reqs = [t for (i, _), t in zip(keep_meta, keep_reqs) if i not in dropped]
        keep_meta = [m for m in keep_meta if m[0] not in dropped]
        print(f"[mrb22] pairs excluded as too long {len(dropped)}/{len(rows)} "
              f"({len(dropped)/max(1,len(rows)):.1%}, limit {budget} tokens)")
        if len(dropped) > 0.1 * len(rows):
            print("  [warning] more than 10% excluded - the items no longer match "
                  "A/B/C/P. Raise --max-model-len further.")
    reqs, meta = keep_reqs, keep_meta
    if not reqs:
        raise SystemExit("No queries left.")

    outs = llm.generate(reqs, sp)
    votes: dict[int, dict[str, str | None]] = defaultdict(dict)
    n_unparsed = 0
    unparsed_rows = []
    for (i, order), o in zip(meta, outs):
        c = parse_choice(o.outputs[0].text)
        if c is None:
            n_unparsed += 1
            votes[i][order] = None
            if a.save_unparsed:
                r = rows[i]
                unparsed_rows.append({"lang": r["lang"], "item_id": str(r["item_id"]),
                                      "category": r["category"], "order": order,
                                      "text": o.outputs[0].text,
                                      "finish_reason": o.outputs[0].finish_reason,
                                      "n_tokens": len(o.outputs[0].token_ids)})
        elif order == "cr":
            votes[i][order] = "chosen" if c == "A" else "rejected"
        else:
            votes[i][order] = "chosen" if c == "B" else "rejected"

    agg = {"n": 0, "cons": 0, "correct": 0}
    by = defaultdict(lambda: {"n": 0, "cons": 0, "correct": 0})
    for i, r in enumerate(rows):
        cr, rc = votes[i].get("cr"), votes[i].get("rc")
        if cr is None or rc is None:
            continue
        consistent = cr == rc
        for d in (agg, by[("lang", r["lang"])], by[("cat", r["category"])]):
            d["n"] += 1
            d["cons"] += consistent
            d["correct"] += consistent and cr == "chosen"

    if a.save_unparsed:
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        up = Path(a.outdir, f"unparsed_{a.alias}.jsonl")
        with open(up, "w") as f:
            for r in unparsed_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"written -> {up} ({len(unparsed_rows)} replies)")

    if a.raw:
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        rp = Path(a.outdir, f"raw_{a.alias}.jsonl")
        with open(rp, "w") as f:
            for i, r in enumerate(rows):
                if i in dropped:
                    continue
                cr, rc = votes[i].get("cr"), votes[i].get("rc")
                valid = cr is not None and rc is not None
                f.write(json.dumps({
                    "key": f"{r['lang']}_{r['item_id']}",
                    "lang": r["lang"], "item_id": str(r["item_id"]),
                    "category": r["category"],
                    "vote_cr": cr, "vote_rc": rc, "valid": valid,
                    "consistent": bool(valid and cr == rc),
                    "correct": bool(valid and cr == rc and cr == "chosen"),
                }, ensure_ascii=False) + "\n")
        print(f"written -> {rp}")

    acc, lo, hi = wilson(agg["correct"], agg["cons"])
    incons = 1 - agg["cons"] / agg["n"] if agg["n"] else float("nan")
    print(f"\n[mrb22] {a.alias}: accuracy(consistent) = {acc:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"[mrb22] consistent {agg['cons']}/{agg['n']}, inconsistency rate "
          f"{incons:.3f}, parse failures {n_unparsed}/{len(meta)}")
    print("  per language (accuracy, inconsistency rate)")
    for key, d in sorted(by.items()):
        if key[0] != "lang":
            continue
        p = d["correct"] / d["cons"] if d["cons"] else float("nan")
        print(f"    {key[1]:9} {p:.3f} / {1 - d['cons'] / d['n']:.3f}  (n={d['n']})")

    summ = {"alias": a.alias, "judge": a.judge, "n": agg["n"],
            "n_consistent": agg["cons"], "accuracy_consistent": acc,
            "accuracy_ci": [lo, hi], "position_inconsistent": incons,
            "unparsed_rate": n_unparsed / max(1, len(meta)),
            "dropped_too_long": len(dropped), "n_rows_total": len(rows),
            "max_model_len": a.max_model_len,
            "by_lang": {k[1]: {"n": d["n"],
                               "acc": d["correct"] / d["cons"] if d["cons"] else None,
                               "incons": 1 - d["cons"] / d["n"]}
                        for k, d in by.items() if k[0] == "lang"},
            "by_category": {k[1]: {"n": d["n"],
                                   "acc": d["correct"] / d["cons"] if d["cons"] else None,
                                   "incons": 1 - d["cons"] / d["n"]}
                            for k, d in by.items() if k[0] == "cat"}}
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    Path(a.outdir, f"summary_{a.alias}.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2))
    print(f"written -> {a.outdir}/summary_{a.alias}.json")


if __name__ == "__main__":
    main()
