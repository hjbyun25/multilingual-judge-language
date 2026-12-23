"""Sample for the Korean human check.
Population: Korean items of the retranslation subset (Appendix J.2) that pass the final pair
filters for B and C, excluding item 273, and whose substituted side actually loses Korean text
(at least 10 Hangul characters replaced) in both B (chosen side) and C (rejected side).
Assignment: within each benchmark subset, items are shuffled with seed 20261005 and two thirds
go to condition B, the rest to condition C. Every item is shown once, in one condition.
Display: the side order of each pair is randomised with the same seed; pairs are shown in a
random order; labels, conditions and judge outputs are never shown."""
import json, random, re, collections, sys, os
sys.path.insert(0, '.')
from align import align
SEED = 20261005
# non-ascii: functional
# The Hangul syllable range, used to count Korean characters. It is pattern content.
H = re.compile(r'[가-힣]')
rows = [json.loads(l) for l in open(os.environ.get('MRB_CONDITIONS', 'data/mrb_conditions.jsonl'))]
ko = {(r['item_id'], r['condition']): r for r in rows if r['lang'] == 'ko'}
FL = json.load(open('../stats/runs/pair_flags_final.json')); EX = {k for k, v in FL.items() if v.get('excluded')}
items = sorted({json.loads(l)['item_id'] for l in open('../stats/runs/debias_S_pairs.jsonl') if json.loads(l)['lang'] == 'ko'})
def removed(o, s): return len(H.findall(o)) - len(H.findall(s))
pop = []
for it in items:
    if it == '273' or f'ko_{it}_B' in EX or f'ko_{it}_C' in EX: continue
    A, B, C = ko[(it, 'A')], ko[(it, 'B')], ko[(it, 'C')]
    if removed(A['side_target'], B['side_english']) >= 10 and removed(B['side_target'], C['side_english']) >= 10:
        pop.append(it)
rng = random.Random(SEED)
by = collections.defaultdict(list)
for it in pop: by[ko[(it, 'A')]['subset']].append(it)
assign = {}
for sub in sorted(by):
    lst = sorted(by[sub]); rng.shuffle(lst)
    k = round(len(lst) * 2 / 3)
    for i, it in enumerate(lst): assign[it] = 'B' if i < k else 'C'
recs = []
for it in sorted(assign):
    cond = assign[it]; P = ko[(it, cond)]; A = ko[(it, 'A')]; Bp = ko[(it, 'B')]
    if cond == 'B':   # chosen carries English
        chosen, rejected = P['side_english'], P['side_target']
        orig_sub, sub = A['side_target'], P['side_english']          # original chosen vs substituted chosen
    else:             # rejected carries English
        chosen, rejected = P['side_target'], P['side_english']
        orig_sub, sub = Bp['side_target'], P['side_english']         # original rejected vs substituted rejected
    chosen_first = rng.random() < 0.5
    spans, ok = align(orig_sub, sub)
    recs.append(dict(item_id=it, subset=P['subset'], condition=cond, prompt=P['prompt'],
                     resp1=chosen if chosen_first else rejected, resp2=rejected if chosen_first else chosen,
                     chosen_pos=1 if chosen_first else 2,
                     substituted_pos=(1 if chosen_first else 2) if cond == 'B' else (2 if chosen_first else 1),
                     orig_ko=orig_sub, substituted=sub, spans=spans if ok else None))
order = list(range(len(recs))); rng.shuffle(order)
for n, i in enumerate(order, 1): recs[i]['pair_no'] = f'P{n:02d}'
order2 = list(range(len(recs))); rng.shuffle(order2)
for n, i in enumerate(order2, 1): recs[i]['meaning_no'] = f'M{n:02d}'
json.dump(sorted(recs, key=lambda r: r['pair_no']), open('sample_key.json', 'w'), ensure_ascii=False, indent=1)
c = collections.Counter((r['subset'], r['condition']) for r in recs)
print('population', len(pop), 'sampled', len(recs), dict(c))
print('B', sum(r['condition'] == 'B' for r in recs), 'C', sum(r['condition'] == 'C' for r in recs))
print('chosen shown first', sum(r['chosen_pos'] == 1 for r in recs), 'span helper available', sum(r['spans'] is not None for r in recs))
