"""M1 judging ability without the translation draw - two draws measure the noise floor.

Why this is needed
------------------
The M1 estimate of judging ability differs by condition (qwen .766, .747, .807). All
three measure the same thing, but chosen was retranslated for each condition and they
diverged (only 170 of 778 identical, median 0.917). So Sec. 5.3 cannot use the drop in
ability (-0.033) as a claim and is holding it back.

That S is the highest for all six judges means the draw for S was systematically good,
which makes M1's S an optimistic value - the real drop may be larger than the one
reported.

Why the conditions are not split
--------------------------------
If chosen and rejected are translated once each and the three conditions share them,
B, C and S become pairs that are identical character for character. Left-right crossing
shows both orders, so at temperature 0 the three necessarily give the same value. The
identity holds automatically, and that fact tells us nothing.

What is measured
----------------
  - The translation is drawn twice. draw 1 and draw 2 chunk sentences differently
  - Each draw judges one condition only, "EN(chosen) against EN(rejected)"
  - M1 judging ability = the mean of the two draws
  - noise floor = |draw 1 - draw 2|

Decision
  |M0's S - M1's S| > noise floor  ->  claim the drop in ability in Sec. 5.3
  otherwise                       ->  hold it back and record the noise floor as a
                                      number in Appendix Q

How the chunking is made to differ
----------------------------------
The original substitution numbers the sentences of one response and translates them in
one call. When the neighbouring sentences change, the wording diverges - that is the
source of the draw. So
  draw 1  the whole response as one chunk (the original way)
  draw 2  the sentences split in half into two chunks, translated separately
Same model, same temperature, same prompt; only the unit of chunking differs.

Usage (two GPUs)
    python gen_m1_draws.py --pairs runs/debias_S_pairs.jsonl \
        --translator $M/Qwen/Qwen2.5-32B-Instruct --tp 2 --out runs/m1_draws
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import gen_conditions as GC
    TRANSLATE_EN, SENT, parse_numbered = GC.TRANSLATE_EN, GC.SENT, GC.parse_numbered
    SRC = "gen_conditions.py"
except Exception:                                        # noqa: BLE001
    # non-ascii: functional
    # The CJK sentence marks below are pattern content, not commentary: without them
    # Chinese and Japanese responses are never split into sentences.
    TRANSLATE_EN = ("Translate each numbered line into natural, fluent English. "
                    "Output ONLY the translations, one per line, with the same "
                    "numbering. No commentary.\n\n{numbered}")
    SENT = re.compile(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])")
    SRC = "built-in copy"

    def parse_numbered(out, k):
        got = {}
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)\s*[.)\]:]\s*(.+)", line)
            if m:
                got[int(m.group(1))] = m.group(2).strip()
        return [got[i] for i in range(1, k + 1)] if set(got) == set(range(1, k + 1)) else None

SINGLE = ("Translate the following sentence into natural, fluent English. "
          "Output ONLY the translation. No commentary.\n\n{text}")
MAX_TOKENS, TEMPERATURE = 1024, 0.0


def chunks(sents, draw):
    """draw 1 = one chunk for the whole thing, draw 2 = two chunks of half each."""
    if draw == 1 or len(sents) < 2:
        return [list(range(len(sents)))]
    h = len(sents) // 2
    return [list(range(h)), list(range(h, len(sents)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--translator", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True, help="Folder for draw1.jsonl, draw2.jsonl")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.pairs)]
    print(f"[draws] {len(rows)} pairs  translation settings from {SRC}  "
          f"max_tokens={MAX_TOKENS} temperature={TEMPERATURE}")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE)

    def run(prompts):
        if not prompts:
            return []
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        return [o.outputs[0].text for o in llm.generate(texts, sp)]

    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    for draw in (1, 2):
        # Within one draw each text is translated once and the three slots share it
        reqs, tasks = [], []
        for i, r in enumerate(rows):
            for key in ("side_target", "side_english", "prompt"):
                sents = [s for s in SENT.split(r[key] or "") if s and s.strip()]
                if not sents:
                    continue
                for ci, idx in enumerate(chunks(sents, draw)):
                    numbered = "\n".join(f"{n+1}. {sents[j]}" for n, j in enumerate(idx))
                    reqs.append(TRANSLATE_EN.format(numbered=numbered))
                    tasks.append((i, key, sents, idx, ci))
        print(f"[draw {draw}] {len(reqs)} translation requests")
        outs = run(reqs)

        # If the numbering breaks, only that chunk's sentences are redone one at a time
        retry, at = [], []
        for n_, ((i, key, sents, idx, ci), out) in enumerate(zip(tasks, outs)):
            if parse_numbered(out, len(idx)) is None:
                for j in idx:
                    retry.append(SINGLE.format(text=sents[j])); at.append((n_, j))
        if retry:
            print(f"[draw {draw}] numbering-parse failures in {len({n for n,_ in at})} "
                  f"chunks -> retrying {len(retry)} sentences")
            rout = run(retry)
            fixed = {}
            for (n_, j), t in zip(at, rout):
                fixed.setdefault(n_, {})[j] = t.strip()
            outs = list(outs)
            for n_, d in fixed.items():
                i, key, sents, idx, ci = tasks[n_]
                if all(j in d and d[j] for j in idx):
                    outs[n_] = "\n".join(f"{k+1}. {d[j]}" for k, j in enumerate(idx))

        merged = {}
        for (i, key, sents, idx, ci), out in zip(tasks, outs):
            en = parse_numbered(out, len(idx))
            if en is None:
                merged.setdefault((i, key), None)
                continue
            d = merged.setdefault((i, key), {})
            if d is None:
                continue
            for j, t in zip(idx, en):
                d[j] = t

        kept = 0
        with open(outdir / f"draw{draw}.jsonl", "w") as f:
            for i, r in enumerate(rows):
                rec, bad = dict(r), False
                for key in ("side_target", "side_english", "prompt"):
                    sents = [s for s in SENT.split(r[key] or "") if s and s.strip()]
                    d = merged.get((i, key))
                    if not sents:
                        continue
                    if d is None or len(d) != len(sents):
                        bad = True; break
                    rec[key] = " ".join(d[j] for j in range(len(sents)))
                if bad:
                    continue
                rec["meta"] = {**(r.get("meta") or {}), "method": "m1_draw",
                               "draw": draw, "translator": Path(a.translator).name,
                               "translate_prompt_src": SRC,
                               "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE}
                rec.pop("template", None)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
        print(f"[draw {draw}] {kept}/{len(rows)} pairs -> {outdir}/draw{draw}.jsonl")


if __name__ == "__main__":
    main()
