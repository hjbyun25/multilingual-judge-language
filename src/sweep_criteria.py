"""Criteria of the ratio sweep, recomputed with the per-ratio code check.
(1) 10-100%: upper bound of condition A's both-orders rate below 0.5.
(2) 20-100%: order-consistent B accuracy below the 0% arm on item-matched pairs, interval excluding zero."""
import json, numpy as np
D = 'runs/ratio_sweep'; FLAG = json.load(open('runs/ratio_sweep/content_flags.json'))
def path(j, r): return f'{D}/audit_{j}_r{r:03d}.jsonl' if j == 'gpt-oss-120b' else f'{D}/audit_{j}_r{r:03d}.jsonl'
def load(p): return {json.loads(l)['id']: json.loads(l) for l in open(p)}
for j in ('qwen2.5-32b', 'gemma3-27b', 'gpt-oss-120b'):
    A = {r: load(path(j, r)) for r in range(0, 101, 10)}; res = []
    for r in range(10, 101, 10):
        # (1)
        rows = [x for i, x in A[r].items() if i.endswith('_A') and i.rsplit('_', 1)[0] not in FLAG and all(v in ('english', 'target') for v in (x.get('vote_te'), x.get('vote_et')))]
        its = sorted({x['id'].rsplit('_', 2)[1] for x in rows}); ix = {t: k for k, t in enumerate(its)}
        M = np.zeros((len(its), 2))
        for x in rows: M[ix[x['id'].rsplit('_', 2)[1]]] += [[x['vote_te'], x['vote_et']].count('english') / 2, 1]
        W = np.random.default_rng(1).multinomial(len(its), [1 / len(its)] * len(its), size=10000)
        hi1 = np.percentile((W @ M[:, 0]) / (W @ M[:, 1]), 97.5)
        # (2)
        pr = []
        for i, x in A[r].items():
            b = i.rsplit('_', 1)[0]
            if not i.endswith('_B') or b in FLAG: continue
            s = A[0].get(i)
            if x.get('consistent') and s and s.get('consistent') and x.get('prefers') and s.get('prefers'):
                pr.append((i.rsplit('_', 2)[1], x['prefers'] == 'english', s['prefers'] == 'english'))
        its = sorted({p[0] for p in pr}); ix = {t: k for k, t in enumerate(its)}; M = np.zeros((len(its), 3))
        for t, bb, ss in pr: M[ix[t]] += [bb, ss, 1]
        W = np.random.default_rng(2).multinomial(len(its), [1 / len(its)] * len(its), size=10000)
        d = (W @ M[:, 0] - W @ M[:, 1]) / (W @ M[:, 2]); lo, hi = np.percentile(d, [2.5, 97.5])
        res.append((r, hi1, (M[:, 0].sum() - M[:, 1].sum()) / M[:, 2].sum(), hi))
    c1 = all(h < 0.5 for _, h, _, _ in res); c2 = all(h < 0 for r, _, _, h in res if r >= 20)
    print(j, 'criterion1', c1, 'max upper %.3f' % max(h for _, h, _, _ in res), '| criterion2', c2, ' B-S at 20%% %+.3f, 100%% %+.3f' % (res[1][2], res[-1][2]))
