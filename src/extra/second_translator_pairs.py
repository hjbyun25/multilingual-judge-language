"""Second-translator replication: rebuild the full-substitution pairs with a non-Qwen translator.

The paper's full-substitution pairs (cross_pairs_sw10.jsonl) were made by translating
every sentence of the target-language response into English with Qwen2.5-32B-Instruct.
Here the same target-language responses are translated again, sentence by sentence,
with the same prompt and the same sentence splitter, by Llama-3.3-70B-Instruct.
Everything else in each row (id, prompt, X0/X1 arm, target side) is copied unchanged,
so the judgments can be compared item by item with the original runs.

Backends
  api   DeepInfra (needs DEEPINFRA_API_KEY; tracks spending; stops at --max-cost)
  vllm  local GPUs (server)

  python3 src/extra/second_translator_pairs.py --backend api \
      --pairs cross_pairs_sw10.jsonl --out runs/cross_pairs_sw10_llama.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# non-ascii: functional
# Identical to gen_conditions.py. The CJK marks are pattern content, so that Chinese and
# Japanese responses are split into sentences.
SENT = re.compile(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])")
TRANSLATE_EN = (
    "Translate each numbered line into natural, fluent English. "
    "Output ONLY the translations, one per line, with the same numbering. "
    "No commentary.\n\n{numbered}"
)
BASE_URL = "https://api.deepinfra.com/v1/openai"


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in SENT.split(text) if s and s.strip()]
    return parts or [text.strip()]


def parse_numbered(out: str, k: int):
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)\]:]\s*(.+)", line)
        if m:
            got[int(m.group(1))] = m.group(2).strip()
    if set(got) != set(range(1, k + 1)):
        return None
    return [got[i] for i in range(1, k + 1)]


def live_prices(model: str, key: str):
    try:
        import urllib.request
        req = urllib.request.Request("https://api.deepinfra.com/models/list",
                                     headers={"Authorization": "Bearer " + key})
        for m in json.load(urllib.request.urlopen(req, timeout=30)):
            if m.get("model_name") == model:
                p = m.get("pricing", {})
                if p.get("type") == "tokens":
                    return (p["cents_per_input_token"] * 1e4, p["cents_per_output_token"] * 1e4)
    except Exception as e:  # noqa: BLE001
        print(f"[tr] price lookup failed ({type(e).__name__}); using fallback")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["api", "vllm"], required=True)
    ap.add_argument("--pairs", default="cross_pairs_sw10.jsonl")
    ap.add_argument("--out", default="runs/cross_pairs_sw10_llama.jsonl")
    ap.add_argument("--cache", default=None, help="translation cache (resume)")
    ap.add_argument("--model", default=None,
                    help="api: DeepInfra id; vllm: local path")
    ap.add_argument("--langs", nargs="*", default=None, help="default: all languages in --pairs")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-cost", type=float, default=0.8, help="api: dollar cap")
    ap.add_argument("--price-in", type=float, default=0.40, help="fallback $/1M if live lookup fails (above list price)")
    ap.add_argument("--price-out", type=float, default=0.60)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.model is None:
        a.model = ("meta-llama/Llama-3.3-70B-Instruct-Turbo" if a.backend == "api"
                   else os.environ.get("LANGJUDGE_TRANSLATOR", "path/to/Llama-3.3-70B-Instruct"))
    cache_path = Path(a.cache or (a.out + ".cache.jsonl"))

    rows = [json.loads(l) for l in open(a.pairs)]
    if a.langs:
        rows = [r for r in rows if r["lang"] in set(a.langs)]
    src = {}
    for r in rows:
        k = f"{r['lang']}_{r['item_id']}"
        src.setdefault(k, r["side_target"])
    print(f"[tr] {len(rows)} rows, {len(src)} unique target responses, "
          f"{len(set(r['lang'] for r in rows))} languages")

    done = {}
    if cache_path.exists():
        for l in open(cache_path):
            try:
                d = json.loads(l)
                done[d["key"]] = d
            except Exception:  # noqa: BLE001
                pass
    todo = [k for k in src if k not in done or done[k].get("english") is None and done[k].get("retry", 0) < 1]
    print(f"[tr] cached {len(done)}, to translate {len(todo)}")

    jobs = []
    for k in todo:
        sents = split_sentences(src[k])
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sents))  # ratio 1.0: all sentences
        jobs.append((k, sents, TRANSLATE_EN.format(numbered=numbered)))
    est_in = sum(len(p) for _, _, p in jobs) / 3.0
    est_out = sum(len(src[k]) for k, _, _ in jobs) / 2.5
    print(f"[tr] estimated tokens: in {est_in/1e6:.3f}M, out {est_out/1e6:.3f}M")
    if a.dry_run:
        return

    fout = open(cache_path, "a")
    lock = threading.Lock()

    def record(k, sents, text, tin, tout):
        en = parse_numbered(text or "", len(sents))
        prev = done.get(k, {})
        d = {"key": k, "n_sent": len(sents),
             "english": " ".join(en) if en else None,
             "retry": prev.get("retry", -1) + 1 if prev else 0,
             "tok_in": tin, "tok_out": tout}
        with lock:
            done[k] = d
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
            fout.flush()

    if not jobs:
        print("[tr] nothing to translate")
    elif a.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="auto",
                  trust_remote_code=True, max_model_len=a.max_model_len)
        tok = llm.get_tokenizer()
        sp = SamplingParams(max_tokens=a.max_tokens, temperature=0.0)
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for _, _, p in jobs]
        for (k, sents, _), o in zip(jobs, llm.generate(texts, sp)):
            record(k, sents, o.outputs[0].text, 0, 0)
    else:
        key = os.environ.get("DEEPINFRA_API_KEY")
        if not key:
            raise SystemExit("DEEPINFRA_API_KEY missing. Export it in the environment first.")
        pr = live_prices(a.model, key) or (a.price_in, a.price_out)
        print(f"[tr] price in ${pr[0]}/1M, out ${pr[1]}/1M; cap ${a.max_cost}")
        cost_path = Path(str(cache_path) + ".cost.json")
        prev_cost = float(json.loads(cost_path.read_text())["spent_usd"]) if cost_path.exists() else 0.0
        st = {"in": 0, "out": 0, "n": 0, "err": 0, "stop": False}
        from openai import OpenAI
        client = OpenAI(base_url=BASE_URL, api_key=key, timeout=180.0, max_retries=0)
        try:
            client.chat.completions.create(model=a.model, max_tokens=3, temperature=0,
                                           messages=[{"role": "user", "content": "Say OK"}])
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[tr] model check failed ({type(e).__name__}: {e}).\n"
                             "Try: --model meta-llama/Llama-3.3-70B-Instruct")

        def spent():
            return prev_cost + st["in"] / 1e6 * pr[0] + st["out"] / 1e6 * pr[1]

        def one(job):
            k, sents, prompt = job
            for t in range(6):
                if st["stop"]:
                    return
                try:
                    r = client.chat.completions.create(
                        model=a.model, temperature=0, max_tokens=a.max_tokens,
                        messages=[{"role": "user", "content": prompt}])
                    u = r.usage
                    with lock:
                        st["in"] += u.prompt_tokens
                        st["out"] += u.completion_tokens
                        st["n"] += 1
                        if spent() >= a.max_cost:
                            st["stop"] = True
                    record(k, sents, r.choices[0].message.content, u.prompt_tokens, u.completion_tokens)
                    return
                except Exception as e:  # noqa: BLE001
                    time.sleep(min(60, 2 ** t * 3))
                    last = e
            with lock:
                st["err"] += 1
            print(f"[tr] failed {k}: {type(last).__name__}")

        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(one, j) for j in jobs]
            for i, _ in enumerate(as_completed(futs), 1):
                if i % 200 == 0:
                    print(f"[tr] {i}/{len(jobs)}  ${spent():.3f}  {(time.time()-t0)/60:.1f}min  err {st['err']}")
        cost_path.write_text(json.dumps({"spent_usd": round(spent(), 6), "model": a.model}))
        print(f"[tr] API done: {st['n']} calls, spent ${spent():.3f} (cap ${a.max_cost}), errors {st['err']}")
        if st["stop"]:
            print("[tr] STOPPED at the spending cap. Output below is partial.")

    fout.close()
    # write pairs
    ok = {k: d["english"] for k, d in done.items() if d.get("english")}
    n_out = 0
    tname = Path(a.model).name
    with open(a.out, "w") as f:
        for r in rows:
            k = f"{r['lang']}_{r['item_id']}"
            if k not in ok:
                continue
            r2 = dict(r)
            r2["side_english"] = ok[k]
            m = r2.get("meta")
            m = dict(m) if isinstance(m, dict) else {"orig_meta": str(m)}
            m.update({"translator": tname, "swap_ratio": 1.0, "note": "non-qwen translator"})
            r2["meta"] = m
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")
            n_out += 1
    fail = len(src) - len(ok)
    print(f"[tr] wrote {n_out} rows -> {a.out}  (unparsed/failed responses {fail}/{len(src)})")


if __name__ == "__main__":
    main()
