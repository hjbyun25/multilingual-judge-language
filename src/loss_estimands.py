"""Paper Sec. 4.4 loss (S minus B, retranslation items) under three estimands, item-clustered bootstrap.
  unmatched : order-consistent accuracy, B and S each on their own consistent pairs (current paper)
  matched   : order-consistent accuracy on pairs consistent in both B and S
  both      : both-orders accuracy (1 / 0.5 / 0) on pairs with valid votes in both B and S"""
import json, sys, os, numpy as np
sys.path.insert(0, 'src'); import flagutil
FL = json.load(open('runs/pair_flags_final.json')); EX = {k for k, v in FL.items() if v.get('excluded')}
ids = {json.loads(l)['id'] for l in open('runs/debias_m1v2_uniq.jsonl')}
def load(p): return [json.loads(l) for l in open(p)]
def ok(r): return all(v in ('english', 'target') for v in (r.get('vote_te'), r.get('vote_et')))
rng = np.random.default_rng(3)
for j in ['qwen2.5-32b','gemma3-27b','llama3.3-70b-fp8','gpt-oss-120b','gemini-2.5-flash','claude-haiku-4.5']:
    seen, R = set(), {}
    for p in (f'runs/judges/audit_{j}.jsonl', f'runs/debias/audit_{j}-m0s.jsonl'):
        for r in load(p):
            if r['id'] in seen or r['id'] in EX or r['id'] not in ids or r.get('condition') not in ('B','S') or not r.get('valid'): continue
            seen.add(r['id']); R[r['id']] = r
    base = sorted({i.rsplit('_', 1)[0] for i in R})
    items = sorted({b.rsplit('_', 1)[1] for b in base}); ix = {t: k for k, t in enumerate(items)}
    V = {m: np.zeros((len(items), 4)) for m in ('unmatched', 'matched', 'both')}  # B num, B den, S num, S den
    for b in base:
        k = ix[b.rsplit('_', 1)[1]]; rb, rs = R.get(b + '_B'), R.get(b + '_S')
        for c, r, o in (('B', rb, 0), ('S', rs, 2)):
            if r and r.get('consistent') and r.get('prefers') is not None:
                V['unmatched'][k, o] += r['prefers'] == 'english'; V['unmatched'][k, o + 1] += 1
        if rb and rs and rb.get('consistent') and rs.get('consistent') and rb.get('prefers') and rs.get('prefers'):
            V['matched'][k] += [rb['prefers'] == 'english', 1, rs['prefers'] == 'english', 1]
        if rb and rs and ok(rb) and ok(rs):
            V['both'][k] += [[rb['vote_te'], rb['vote_et']].count('english') / 2, 1, [rs['vote_te'], rs['vote_et']].count('english') / 2, 1]
    W = rng.multinomial(len(items), [1 / len(items)] * len(items), size=10000)
    out = []
    for m, v in V.items():
        pt = v[:, 2].sum() / v[:, 3].sum() - v[:, 0].sum() / v[:, 1].sum()
        bs = (W @ v[:, 2]) / (W @ v[:, 3]) - (W @ v[:, 0]) / (W @ v[:, 1]); lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(f'{m} {pt:+.3f} [{lo:+.3f},{hi:+.3f}] nB={int(v[:,1].sum())}')
    print(f'{j:17s} ' + '   '.join(out))
