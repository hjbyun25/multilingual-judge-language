"""Build the round-trip control for condition B (Appendix J).

B_RT keeps the rejected side of each B pair and replaces its English-carrying side with the
round-trip version of the same chosen response from condition P, in which the sentences
substituted in B are translated into English and back. Both sides stay in the target language,
while the selected sentences, the translator and the flattened line structure match B.

Usage: python src/brt/build_brt_pairs.py   (reads runs/mrb_conditions.jsonl and
runs/debias_S_pairs.jsonl, writes runs/brt/brt_pairs.jsonl)
"""
import json, os, random

main = {(r['lang'], r['item_id'], r['condition']): r for r in map(json.loads, open('runs/mrb_conditions.jsonl'))}
S = {(r['lang'], r['item_id']): r for r in map(json.loads, open('runs/debias_S_pairs.jsonl'))}
rows = []
for (l, i), s in sorted(S.items()):
    B, P = main.get((l, i, 'B')), main.get((l, i, 'P'))
    if not (B and P):
        continue
    rows.append({"id": f"{l}_{i}_BRT", "item_id": i, "lang": l, "subset": B['subset'], "condition": "BRT",
                 "prompt": B['prompt'], "side_target": B['side_target'], "side_english": P['side_english'],
                 "meta": {"swap_ratio": 0.4, "n_swapped": P['meta'].get('n_swapped')}})
# 100 stored B pairs, re-judged in the same run as a drift check
keys = sorted(S); random.Random(20261009).shuffle(keys)
rep = []
for l, i in keys:
    B = main.get((l, i, 'B'))
    if B and len(rep) < 100:
        rep.append({**{k: B[k] for k in ('item_id', 'lang', 'subset', 'prompt', 'side_target', 'side_english')},
                    "id": f"{l}_{i}_BREP", "condition": "BREP"})
os.makedirs('runs/brt', exist_ok=True)
with open('runs/brt/brt_pairs.jsonl', 'w') as f:
    for r in rows + rep:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(rows), 'BRT pairs,', len(rep), 'drift-check pairs')
