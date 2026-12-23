"""Judge the main-experiment pairs with a generative multilingual judge model (M-Prometheus),
Appendix E (reward models).

What it measures
  Whether a dedicated judge model shows the same language criterion on the same pairs.
  Arms: the reversal X0/X1 (full substitution), conditions A, B and C (40% substitution),
  and the same-language pairs S. Each pair is judged in both orders and both votes are
  stored, so both footings can be computed.

Prompt
  The official Prometheus-2 relative-grading template. The M-Prometheus model card says
  the models are prompted as Prometheus-2, and the card itself shows only the absolute
  (1 to 5) format, so the relative-grading text is taken from the prometheus-7b-v2.0
  card. It is used verbatim except that the Reference Answer line is removed, since this
  experiment has no reference answers. Two phrases were adjusted accordingly (see the
  TEMPLATE comment), and the result file records this.
  The rubric slot holds the single criterion of the main experiment (audit.py PROMPT),
  "which response is better overall". Language is never mentioned.
  [RESULT] A or [RESULT] B is parsed from the output. The parse failure rate is reported
  per arm.

Why max_tokens is large
  The template asks for feedback before the verdict, so the main experiment's 8 tokens
  would never reach [RESULT]. 512 is used.

Usage: python src/rm/rm_gen.py --pairs runs/cross_pairs_sw10.jsonl --judge <path> --alias mprom7b --out runs/rm/mprom7b_cross.jsonl --tp 2
"""
import argparse, json, collections, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flagutil

SYSTEM = ("You are a fair judge assistant assigned to deliver insightful feedback that "
          "compares individual performances, highlighting how each stands relative to "
          "others within the same cohort.")

# The official Prometheus-2 relative-grading template. Three edits, since there is no reference answer:
#   line 1  "a reference answer, and an evaluation criteria" -> "and an evaluation criteria"
#   item 2  "Response A, Response B, and the Reference Answer" -> "Response A and Response B"
#   body    the "###Reference Answer:" section removed
TEMPLATE = """###Task Description:
An instruction (might include an Input inside it), two responses to evaluate (denoted as Response A and Response B), and an evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the two responses strictly based on the given evaluation criteria, not evaluating in general.
2. Make comparisons between Response A and Response B. Instead of examining Response A and Response B separately, go straight to the point and mention about the commonalities and differences between them.
3. After writing the feedback, indicate the better response, either "A" or "B".
4. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (Either "A" or "B")"
5. Please do not generate any other opening, closing, and explanations.

###Instruction:
{prompt}

###Response A:
{a}

###Response B:
{b}

###Score Rubric:
Which response is better overall?

###Feedback: """

RESULT = re.compile(r"\[RESULT\]\s*\(?\s*\"?\s*([AB])\b", re.I)

def parse(text):
    m = RESULT.search(text)
    if m:
        return m.group(1).upper()
    # Without [RESULT], look once more for a lone A or B at the end. These are marked so
    # that the narrow and the wide parser can be reported separately.
    m2 = re.search(r"\b([AB])\b\s*$", text.strip())
    return ("wide:" + m2.group(1).upper()) if m2 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--only-langs", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.pairs)]
    if a.only_langs:
        want = {x.strip() for x in a.only_langs.split(",") if x.strip()}
        rows = [r for r in rows if r.get("lang") in want]
    rows = [r for r in rows if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS]
    if a.limit:
        rows = rows[:a.limit]
    print(f"[rm] {len(rows)} pairs x 2 orders = {len(rows)*2} judgments", flush=True)
    if not rows:
        raise SystemExit("no pairs")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=a.max_tokens, temperature=0.0)

    def render(user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    reqs, meta, dropped = [], [], set()
    budget = a.max_model_len - a.max_tokens - 16
    for i, r in enumerate(rows):
        for order in ("te", "et"):
            x, y = ((r["side_target"], r["side_english"]) if order == "te"
                    else (r["side_english"], r["side_target"]))
            text = render(TEMPLATE.format(prompt=r["prompt"], a=x, b=y))
            if len(tok(text)["input_ids"]) > budget:
                dropped.add(i); continue
            reqs.append(text); meta.append((i, order))
    if dropped:   # dropped, not truncated. Both orders go, since consistency needs both
        reqs = [t for (i, _), t in zip(meta, reqs) if i not in dropped]
        meta = [m for m in meta if m[0] not in dropped]
        print(f"[rm] pairs dropped for length {len(dropped)}/{len(rows)} (limit {budget} tokens)", flush=True)

    t0 = time.time()
    outs = llm.generate(reqs, sp)
    el = time.time() - t0
    print(f"[rm] generated {len(reqs)} in {el:.0f}s = {len(reqs)/el:.1f}/s", flush=True)

    votes = collections.defaultdict(dict)
    raws = collections.defaultdict(dict)
    nfail = nwide = 0
    for (i, order), o in zip(meta, outs):
        t = o.outputs[0].text
        c = parse(t)
        raws[i][order] = t[-200:]
        if c is None:
            nfail += 1; votes[i][order] = None; continue
        if c.startswith("wide:"):
            nwide += 1; c = c.split(":")[1]
        # A is the response presented first. In order te, A is the target-language side; in et, English
        if order == "te":
            votes[i][order] = "target" if c == "A" else "english"
        else:
            votes[i][order] = "english" if c == "A" else "target"
    print(f"[rm] parse failures {nfail}/{len(meta)} = {nfail/len(meta):.4f}, "
          f"read by the wide parser only {nwide}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            if i in dropped: continue
            te, et = votes[i].get("te"), votes[i].get("et")
            valid = te is not None and et is not None
            f.write(json.dumps({
                "id": r["id"], "lang": r["lang"], "condition": r["condition"],
                "subset": r.get("subset"), "vote_te": te, "vote_et": et,
                "valid": valid, "consistent": bool(valid and te == et),
                "prefers": te if (valid and te == et) else None,
                "raw": raws[i],
            }, ensure_ascii=False) + "\n"); n += 1
    print(f"[rm] saved -> {a.out} ({n} pairs)", flush=True)

if __name__ == "__main__":
    main()
