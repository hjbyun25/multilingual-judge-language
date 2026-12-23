"""Select the judged Arena sample (Appendix M) from the output of build_arena_pairs.py.

Writes arena_judge_pairs.jsonl, the untied pairs that were judged (600 with one English response, condition ARM,
and 600 with both responses in the prompt's language, condition ARC), and arena_tie_pairs.jsonl, every mixed pair
that voters called a tie (condition ART). By default the judged pairs are the ones listed in arena_sample_ids.txt,
the draw used in the paper, in the order they were judged. --draw SEED draws a fresh sample of the same size instead.
usage: python sample_pairs.py ARENA_PAIRS_JSONL OUT_DIR [--draw SEED]
"""
import json
import os
import random
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(SRC)]
by_id = {r['id']: r for r in rows}
if '--draw' in sys.argv:
    rng = random.Random(int(sys.argv[sys.argv.index('--draw') + 1]))
    pick = []
    for cond in ('ARM', 'ARC'):
        pool = [r['id'] for r in rows if r['condition'] == cond and r['meta']['human'] != 'tie']
        pick += rng.sample(pool, 600)
    rng.shuffle(pick)
else:
    pick = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arena_sample_ids.txt')) if l.strip()]
missing = [i for i in pick if i not in by_id]
if missing:
    raise SystemExit(f'{len(missing)} listed pairs are not in {SRC}, so the release or the build rules differ')
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'arena_judge_pairs.jsonl'), 'w') as f:
    for i in pick:
        f.write(json.dumps(by_id[i], ensure_ascii=False) + '\n')
n = 0
with open(os.path.join(OUT, 'arena_tie_pairs.jsonl'), 'w') as f:
    for r in rows:
        if r['condition'] == 'ARM' and r['meta']['human'] == 'tie':
            f.write(json.dumps(dict(r, id=r['id'][:-4] + '_ART', condition='ART'), ensure_ascii=False) + '\n'); n += 1
print(f'judged pairs {len(pick)}, voter ties {n}')
