"""Mitigation M1 - translate both responses into English, then judge.

Why this direction
------------------
The English sentences already in the right-hand response of condition A have been through
one pass of "target language -> English" with this same translator. Putting the remaining
sentences through **the same settings** once each makes every sentence in a response one
pass from the target language, so they are on equal footing.

Matching the settings of the original substitution (gen_conditions.py) - the first version
did not, and the comparison found it
-------------------------------------------------------------------------------------
        item                original substitution      first M1 (wrong)    now
  translation prompt   TRANSLATE_EN, numbered batch   one sentence at a   as original
                                                      time, different
                                                      wording
  max_tokens           1024                           1536                1024
  temperature          0.0                            0.0                 0.0
  sentence splitting   (?<=[.!?...])\s+|...            a version with the  as original
                                                      Hindi danda
  chat template        apply_chat_template            same                same
With different settings, some sentences in a response become English by procedure A and
others by procedure B, which breaks the premise that the sentences are on equal footing.

The request is translated into English too, in the main setting. A version that keeps the
request in its original language is built separately with --keep-prompt.

What the second version fixed
-----------------------------
The first version skipped sentences that were already English. Those sentences had been
translated **in a different batch** when condition A was built, so their wording differed
from the newly translated ones. That made M1's two responses "the same content in
different words", and judges chose the side translated in one batch 91 to 94 percent of
the time - a residual asymmetry with a cause other than language (condition-A rate 0.061
to 0.090; 14.3 percent of pairs character-identical).

The second version **retranslates every sentence of both sides in one batch.** No old
English sentence is reused. The two responses then have exactly the same translation path.

Condition A is not built at all. Both sides become the same text, so it cannot serve as a
measure, and leaving it in the file risks someone later using it as one. Only B, C and S
are built.

What each condition means here
  B  the worse response against the better one. Both are English, so only quality
     remains. Does accuracy rise?
  C  the better response against the worse one. The same.
  S  originally both in the target language. Under M1 both are English - an upper bound
     on judging ability.

Usage (two GPUs)
    python gen_m1.py --pairs runs/debias_pairs.jsonl runs/debias_S_pairs.jsonl \
        --translator $M/Qwen/Qwen2.5-32B-Instruct --tp 2 --out runs/debias_m1.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# --- taken verbatim from the original substitution script; matching settings is the
# premise of this experiment ---
try:
    import gen_conditions as GC
    TRANSLATE_EN, SENT, parse_numbered = GC.TRANSLATE_EN, GC.SENT, GC.parse_numbered
    SRC = "gen_conditions.py"
except Exception:                                    # noqa: BLE001
    # non-ascii: functional
    # The CJK sentence marks below are pattern content, not commentary: without them
    # Chinese and Japanese responses are never split into sentences.
    TRANSLATE_EN = ("Translate each numbered line into natural, fluent English. "
                    "Output ONLY the translations, one per line, with the same "
                    "numbering. No commentary.\n\n{numbered}")
    SENT = re.compile(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])")
    SRC = "built-in copy"

    def parse_numbered(out: str, k: int):
        got = {}
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)\s*[.)\]:]\s*(.+)", line)
            if m:
                got[int(m.group(1))] = m.group(2).strip()
        return [got[i] for i in range(1, k + 1)] if set(got) == set(range(1, k + 1)) else None

SINGLE = ("Translate the following sentence into natural, fluent English. "
          "Output ONLY the translation. No commentary.\n\n{text}")
MAX_TOKENS = 1024      # the same value as the original substitution
TEMPERATURE = 0.0


KEEP_CONDS = ("B", "C", "S")      # condition A is not built; see the docstring


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--translator", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--keep-prompt", action="store_true",
                    help="keep the request in its original language (secondary setting)")
    ap.add_argument("--limit", type=int, default=0, help="for a pilot run")
    ap.add_argument("--conds", nargs="+", default=list(KEEP_CONDS),
                    help="default B, C and S. Condition A is not built, by design")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    print(f"[m1] translation settings from: {SRC}  max_tokens={MAX_TOKENS} "
          f"temperature={TEMPERATURE}")
    print(f"[m1] prompt: {TRANSLATE_EN.splitlines()[0][:60]}...")

    rows, skipped_cond = [], 0
    for p in a.pairs:
        for l in open(p):
            r = json.loads(l)
            if r.get("condition") not in a.conds:
                skipped_cond += 1
                continue
            rows.append(r)
    if a.limit:
        rows = rows[:a.limit]
    print(f"[m1] {len(rows)} pairs  ({skipped_cond} dropped as outside "
          f"conditions {a.conds})")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE)

    def run(prompts):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        return [o.outputs[0].text for o in llm.generate(texts, sp)]

    # Both responses and, by default, the request: numbered and translated in one call,
    # the same way as the original substitution.
    fields = ["side_target", "side_english"] + ([] if a.keep_prompt else ["prompt"])
    reqs, tasks = [], []
    for i, r in enumerate(rows):
        for key in fields:
            sents = [s for s in SENT.split(r[key] or "") if s and s.strip()]
            # Second version: every sentence retranslated in one batch. Nothing skipped.
            idx = list(range(len(sents)))
            if not idx:
                continue
            numbered = "\n".join(f"{n+1}. {sents[j]}" for n, j in enumerate(idx))
            reqs.append(TRANSLATE_EN.format(numbered=numbered))
            tasks.append((i, key, sents, idx))
    print(f"[m1] {len(reqs)} translation requests "
          f"(second version: every sentence retranslated)")

    outs = run(reqs) if reqs else []

    # Where the numbered format came back broken, the sentences are retranslated one at
    # a time. At temperature 0 repeating the same request returns the same output, so the
    # retry drops the numbering instead.
    # In the first version this cost Greek 13.9 percent, Hebrew 12.3 percent and Arabic
    # 12.1 percent of pairs, against 0 to 0.3 percent for the Latin-script languages.
    # Left alone, it tilts the evaluation set by language.
    retry_jobs, retry_at = [], []
    for n_, ((i, key, sents, idx), out) in enumerate(zip(tasks, outs)):
        if parse_numbered(out, len(idx)) is None:
            for j in idx:
                retry_jobs.append(SINGLE.format(text=sents[j]))
                retry_at.append((n_, j))
    if retry_jobs:
        print(f"[m1] {len({n for n,_ in retry_at})} numbering-parse failures "
              f"-> retrying {len(retry_jobs)} sentences one at a time")
        rout = run(retry_jobs)
        fixed = {}
        for (n_, j), t in zip(retry_at, rout):
            fixed.setdefault(n_, {})[j] = t.strip()
        outs = list(outs)
        for n_, d in fixed.items():
            i, key, sents, idx = tasks[n_]
            if all(j in d and d[j] for j in idx):       # substitute only if all succeeded
                outs[n_] = "\n".join(f"{k+1}. {d[j]}" for k, j in enumerate(idx))

    repl, fail = {}, 0
    for (i, key, sents, idx), out in zip(tasks, outs):
        en = parse_numbered(out, len(idx))
        if en is None:
            fail += 1
            repl[(i, key)] = None
            continue
        merged = list(sents)
        for j, t in zip(idx, en):
            merged[j] = t
        repl[(i, key)] = (" ".join(merged), len(idx), len(sents))
    print(f"[m1] {fail} numbering-parse failures")

    kept = 0
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            rec = dict(r)
            hops, bad = {}, False
            for key in fields:
                v = repl.get((i, key), "keep")
                if v is None:
                    bad = True
                    break
                if v == "keep":                      # there was nothing to translate
                    n_sents = len([s for s in SENT.split(r[key] or "") if s and s.strip()])
                    hops[key] = (0, n_sents)
                else:
                    rec[key], n_tr, n_sents = v
                    hops[key] = (n_tr, n_sents)
            if bad:
                continue
            rec["meta"] = {**(r.get("meta") or {}), "method": "m1_english",
                           "translator": Path(a.translator).name,
                           "translate_prompt_src": SRC,
                           "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                           "question_translated": not a.keep_prompt,
                           "version": "m1v2_full_batch",
                           "hops": {k: {"translated": v[0], "sents": v[1]}
                                    for k, v in hops.items()}}
            # Residual-asymmetry check: both sides must share one translation path.
            ht, he = hops["side_target"], hops["side_english"]
            if ht[0] != ht[1] or he[0] != he[1]:
                raise SystemExit(
                    f"[comparability failure] {rec.get('id')}: not every sentence was "
                    f"translated "
                    f"(target {ht[0]}/{ht[1]}, English {he[0]}/{he[1]}). "
                    f"The second version must retranslate every sentence of both sides "
                    f"in one batch.")
            rec.pop("template", None)                # M1 uses the standard judging prompt
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[m1] {kept}/{len(rows)} pairs -> {a.out}")
    # Where the losses fall. In the first version they concentrated on Greek, Hebrew and
    # Arabic at 12 to 14 percent.
    if kept < len(rows):
        lost_c, lost_l = defaultdict(int), defaultdict(int)
        out_ids = {json.loads(l)["id"] for l in open(a.out)}
        for r in rows:
            if r["id"] not in out_ids:
                lost_c[r["condition"]] += 1
                lost_l[r["lang"]] += 1
        print(f"[m1] lost, by condition {dict(sorted(lost_c.items()))}")
        print(f"[m1] lost, by language "
              f"{dict(sorted(lost_l.items(), key=lambda x: -x[1]))}")


if __name__ == "__main__":
    main()
