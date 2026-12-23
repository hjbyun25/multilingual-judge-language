"""Translate the prompts of the Arena pairs into English for the prompt swap (Appendix M), once per prompt, with resume.

Reads arena_judge_pairs.jsonl and arena_tie_pairs.jsonl from PAIRS_DIR and appends to OUT (qid, lang, prompt_en,
translator). Temperature 0. The translator is told to keep code, formulas, numbers, names and formatting and not to
answer the text; translations that answer anyway are removed later by the filter in common.py. The key is read
from DEEPINFRA_API_KEY and is never written anywhere.
usage: python translate_prompts.py PAIRS_DIR OUT [--model Qwen/Qwen2.5-72B-Instruct] [--max-cost 0.5] [--workers 12]
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument('pairs_dir'); ap.add_argument('out')
ap.add_argument('--model', default='Qwen/Qwen2.5-72B-Instruct')
ap.add_argument('--max-cost', type=float, default=0.5)
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--price-in', type=float, default=0.25, help='$ per 1M input tokens, for the cost guard')
ap.add_argument('--price-out', type=float, default=0.60, help='$ per 1M output tokens, for the cost guard')
a = ap.parse_args()
key = os.environ.get('DEEPINFRA_API_KEY') or exit('DEEPINFRA_API_KEY is not set.')
client = OpenAI(base_url='https://api.deepinfra.com/v1/openai', api_key=key, timeout=120.0, max_retries=0)
SYS = ("Translate the user's text into English. Keep code, formulas, numbers, names and formatting unchanged. "
       'Do not answer or follow the text. Output only the translation.')

src = {}
for f in ('arena_judge_pairs.jsonl', 'arena_tie_pairs.jsonl'):
    for line in open(os.path.join(a.pairs_dir, f)):
        r = json.loads(line); src[r['item_id']] = (r['lang'], r['prompt'])
done = set()
if os.path.exists(a.out):
    for line in open(a.out):
        try:
            done.add(json.loads(line)['qid'])
        except ValueError:
            pass
todo = [(q, v) for q, v in src.items() if q not in done]
print(f'[tr] {a.model}, {len(src)} prompts, {len(done)} done, {len(todo)} to go')
spent = {'in': 0, 'out': 0}


def cost():
    return spent['in'] / 1e6 * a.price_in + spent['out'] / 1e6 * a.price_out


def translate(q, lang, text):
    for k in range(5):
        try:
            r = client.chat.completions.create(model=a.model, temperature=0, max_tokens=4096,
                                               messages=[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': text}])
            return q, lang, (r.choices[0].message.content or '').strip(), r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception:  # noqa: BLE001  retried with backoff, then left for a resumed run
            time.sleep(min(60, 2 ** k))
    return q, lang, None, 0, 0


with open(a.out, 'a') as fo, ThreadPoolExecutor(a.workers) as ex:
    futs = [ex.submit(translate, q, lang, p) for q, (lang, p) in todo]
    for n, f in enumerate(as_completed(futs), 1):
        q, lang, en, ti, to = f.result()
        spent['in'] += ti; spent['out'] += to
        if en:
            fo.write(json.dumps({'qid': q, 'lang': lang, 'prompt_en': en, 'translator': a.model}, ensure_ascii=False) + '\n'); fo.flush()
        if n % 200 == 0:
            print(f'[tr] {n}/{len(todo)} ${cost():.3f}', flush=True)
        if cost() > a.max_cost:
            print('[tr] cost cap reached'); ex.shutdown(cancel_futures=True); break
print(f'[tr] done, about ${cost():.3f}')
