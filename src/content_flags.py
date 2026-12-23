"""Per-ratio code-content check for the ratio sweep (filters.content_changed, substituted
response against its own original). A pair flagged at any ratio is dropped from every ratio,
so the item set stays fixed along the curve."""
import json, sys, collections
sys.path.insert(0, 'src')
from mcpair.filters import content_changed
D = 'runs/ratio_sweep'
def load(r): return {json.loads(l)['id']: json.loads(l) for l in open(f'{D}/pairs_r{r:03d}.jsonl')}
P0 = load(0); flag = collections.defaultdict(set); per = {}
for r in range(10, 101, 10):
    P = load(r); n = collections.Counter()
    for i, x in P.items():
        b, c = i.rsplit('_', 1)
        if c in ('A', 'B'): orig = P0[f'{b}_A']['side_target']
        else: orig = P0[f'{b}_C']['side_english']
        if content_changed(orig, x['side_english']): flag[b].add(c); n[c] += 1
    per[r] = dict(n)
print('flagged rows per ratio', per)
print('base pairs flagged at any ratio', len(flag), ' by condition', collections.Counter(c for v in flag.values() for c in v))
json.dump({b: sorted(v) for b, v in flag.items()}, open('runs/ratio_sweep/content_flags.json', 'w'))
