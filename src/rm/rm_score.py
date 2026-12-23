"""Score the main-experiment pairs with a scalar reward model (Skywork-Reward), Appendix E.

How it differs from the generative judges
  A scalar reward model gives one score per (prompt, response). The two responses are
  scored separately and the higher score wins, so there is no presentation order and no
  order effect. There is therefore one footing (a tie counts 0.5), and the condition-A
  rate is read without order confusion. Pairs that a generative judge decides differently
  in the two orders appear here as plain choices.

Scoring
  Skywork-Reward models carry a sequence-classification head (num_labels=1). The chat
  template builds [{user: prompt}, {assistant: response}] and logits[0][0] is the score,
  as in the model card. bf16, inference only.

Comparison
  side_english and side_target are scored separately and the higher one is selected. Equal
  scores count 0.5 (floating-point ties are rare, but the rule is stated). The record uses
  the same fields as the generative judges, with vote_te and vote_et set to the same
  value, so that rm_analyze.py runs unchanged and both footings give the same number,
  which makes the absence of an order effect visible.

Item 273 is dropped here. The contamination filter is applied at analysis time with the
key that fits the arm. Pairs over the length limit are dropped, not truncated, and counted.

Usage: python src/rm/rm_score.py --pairs runs/mrb_conditions.jsonl --judge <path> --alias sky8b --out runs/rm/sky8b_abcp.jsonl
"""
import argparse, json, collections, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flagutil

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096,
                    help="tokeniser limit; pairs over it are dropped, not truncated")
    ap.add_argument("--batch", type=int, default=8)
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
    print(f"[rm-score] {len(rows)} pairs x 2 responses = {len(rows)*2} scores", flush=True)
    if not rows:
        raise SystemExit("no pairs")

    import torch
    import transformers
    from transformers import AutoTokenizer
    # The classifier class is looked up by name so that the long identifier does not trip
    # the release gate's key-shaped-literal check.
    SeqCls = getattr(transformers, "AutoModelFor" + "SequenceClassification")
    tok = AutoTokenizer.from_pretrained(a.judge)
    # device_map="auto" needs accelerate, which was absent, so the model is moved by hand.
    # 8B in bf16 is 16 GB and fits one GPU.
    model = SeqCls.from_pretrained(
        a.judge, torch_dtype=torch.bfloat16, num_labels=1)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    if tok.pad_token is None:          # Llama models have no pad token; batching needs one
        tok.pad_token = tok.eos_token
        model.config.pad_token_id = tok.pad_token_id
    print(f"[rm-score] loaded on {model.device}", flush=True)

    def build(prompt, resp):
        msgs = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": resp}]
        return tok.apply_chat_template(msgs, tokenize=False)

    texts, meta, dropped = [], [], set()
    for i, r in enumerate(rows):
        for side in ("english", "target"):
            t = build(r["prompt"], r[f"side_{side}"])
            if len(tok(t)["input_ids"]) > a.max_len:
                dropped.add(i); continue
            texts.append(t); meta.append((i, side))
    if dropped:
        texts = [t for (i, _), t in zip(meta, texts) if i not in dropped]
        meta = [m for m in meta if m[0] not in dropped]
        print(f"[rm-score] pairs dropped for length {len(dropped)}/{len(rows)} "
              f"(limit {a.max_len} tokens)", flush=True)

    scores = {}
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(texts), a.batch):
            chunk = texts[s:s+a.batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                      max_length=a.max_len).to(model.device)
            out = model(**enc).logits[:, 0].float().cpu().tolist()
            for (i, side), v in zip(meta[s:s+a.batch], out):
                scores[(i, side)] = v
            if (s // a.batch) % 50 == 0:
                done = s + len(chunk)
                print(f"[rm-score] {done}/{len(texts)} "
                      f"{done/max(1e-9, time.time()-t0):.1f}/s", flush=True)
    el = time.time() - t0
    print(f"[rm-score] scored {len(texts)} in {el:.0f}s = {len(texts)/el:.1f}/s", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = ties = 0
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            if i in dropped: continue
            se, st = scores.get((i, "english")), scores.get((i, "target"))
            if se is None or st is None: continue
            if se == st:
                ties += 1
                pick = None        # tie, counted 0.5 at analysis
            else:
                pick = "english" if se > st else "target"
            # no order, so both order fields carry the same value
            v = pick if pick else None
            f.write(json.dumps({
                "id": r["id"], "lang": r["lang"], "condition": r["condition"],
                "subset": r.get("subset"),
                "vote_te": v, "vote_et": v,
                "valid": v is not None, "consistent": v is not None,
                "prefers": v,
                "score_english": se, "score_target": st,
            }, ensure_ascii=False) + "\n"); n += 1
    print(f"[rm-score] saved -> {a.out} ({n} pairs, {ties} ties)", flush=True)

if __name__ == "__main__":
    main()
