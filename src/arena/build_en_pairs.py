"""Make English-prompt copies of the Arena pairs for the prompt swap (Appendix M), with both responses unchanged.

Each copy keeps the pair, replaces the prompt by its translation and appends _E to the id and the condition
(ARM_E, ART_E, ARC_E). Pairs whose prompt has no translation are counted and skipped. The translation filter is
applied at analysis time, so every translated pair is judged.
usage: python build_en_pairs.py PAIRS_DIR PROMPTS_EN OUT
"""
import json
import os
import sys

PAIRS_DIR, PROMPTS_EN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
en = {json.loads(l)['qid']: json.loads(l)['prompt_en'] for l in open(PROMPTS_EN)}
n = miss = 0
with open(OUT, 'w') as fo:
    for f in ('arena_judge_pairs.jsonl', 'arena_tie_pairs.jsonl'):
        for line in open(os.path.join(PAIRS_DIR, f)):
            r = json.loads(line)
            if r['item_id'] not in en:
                miss += 1; continue
            r = dict(r, prompt=en[r['item_id']], id=r['id'] + '_E', condition=r['condition'] + '_E')
            fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('English-prompt pairs', n, 'missing translation', miss)
