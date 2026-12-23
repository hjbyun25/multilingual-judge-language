"""Sec. 4.4 on the both-orders footing. Each pair scores 1, 0.5 or 0 by how many orders pick the
benchmark-preferred side. B and C are each compared with S on the same pairs."""
import json, sys, numpy as np
sys.path.insert(0, 'src'); import flagutil
FL = json.load(open('runs/pair_flags_final.json')); EX = {k for k, v in FL.items() if v.get('excluded')}
ids = {json.loads(l)['id'] for l in open('runs/debias_m1v2_uniq.jsonl')}
def load(p): return [json.loads(l) for l in open(p)]
def ok(r): return r and all(v in ('english', 'target') for v in (r.get('vote_te'), r.get('vote_et')))
for j in ['qwen2.5-32b','gemma3-27b','llama3.3-70b-fp8','gpt-oss-120b','gemini-2.5-flash','claude-haiku-4.5']:
    seen, R = set(), {}
    for p in (f'runs/judges/audit_{j}.jsonl', f'runs/debias/audit_{j}-m0s.jsonl'):
        for r in load(p):
            if r['id'] in seen or r['id'] in EX or r['id'] not in ids or r.get('condition') not in ('B','C','S') or not r.get('valid'): continue
            seen.add(r['id']); R[r['id']] = r
    base = sorted({i.rsplit('_', 1)[0] for i in R}); items = sorted({b.rsplit('_', 1)[1] for b in base}); ix = {t: k for k, t in enumerate(items)}
    W = np.random.default_rng(3).multinomial(len(items), [1 / len(items)] * len(items), size=10000)
    res = []
    for c in 'BC':
        M = np.zeros((len(items), 3))
        for b in base:
            x, s = R.get(f'{b}_{c}'), R.get(f'{b}_S')
            if ok(x) and ok(s):
                e = [x['vote_te'], x['vote_et']].count('english'); es = [s['vote_te'], s['vote_et']].count('english')
                M[ix[b.rsplit('_', 1)[1]]] += [e / 2 if c == 'B' else (2 - e) / 2, es / 2, 1]
        acc, sacc = M[:, 0].sum() / M[:, 2].sum(), M[:, 1].sum() / M[:, 2].sum()
        d = (W @ M[:, 1] - W @ M[:, 0]) / (W @ M[:, 2]) if c == 'B' else (W @ M[:, 0] - W @ M[:, 1]) / (W @ M[:, 2])
        lo, hi = np.percentile(d, [2.5, 97.5])
        res.append(f'{c}: acc {acc:.3f} S {sacc:.3f} {"loss" if c=="B" else "gain"} {(sacc-acc) if c=="B" else (acc-sacc):+.3f} [{lo:+.3f},{hi:+.3f}] n={int(M[:,2].sum())}')
    print(f'{j:17s} ' + '   '.join(res))
