"""Ratio sweep figures and table. Pairs valid in all 11 ratios (both orders parsed), per judge,
without pairs whose code content changed at any ratio (content_flags.py).
Accuracy is the both-orders score (1, 0.5, 0). B and C gaps are item-matched against the 0% arm
(which is the same-language condition S). Intervals: 10,000 resamples of source items."""
import json, csv, numpy as np
D = 'runs/ratio_sweep'; R = list(range(0, 101, 10))
def path(j, r): return f'{D}/audit_{j}_r{r:03d}.jsonl' if j == 'gpt-oss-120b' else f'{D}/audit_{j}_r{r:03d}.jsonl'
def load(p): return {json.loads(l)['id']: json.loads(l) for l in open(p)}
def ok(x): return all(v in ('english', 'target') for v in (x.get('vote_te'), x.get('vote_et')))
out = []
for j in ('qwen2.5-32b', 'gemma3-27b', 'gpt-oss-120b'):
    A = {r: load(path(j, r)) for r in R}
    ids = set.intersection(*[{i for i, x in A[r].items() if ok(x)} for r in R])
    base = {i.rsplit('_', 1)[0] for i in ids}
    FLAG = json.load(open('runs/ratio_sweep/content_flags.json'))
    base = {b for b in base if all(f'{b}_{c}' in ids for c in 'ABC') and b not in FLAG}
    items = sorted({b.rsplit('_', 1)[1] for b in base}); ix = {t: k for k, t in enumerate(items)}
    rng = np.random.default_rng(20261005)
    W = rng.multinomial(len(items), [1 / len(items)] * len(items), size=10000)
    def mat(r):
        M = np.zeros((len(items), 6))  # Bscore, Cscore, n, Aeng, Aorder, Atarget
        for b in base:
            k = ix[b.rsplit('_', 1)[1]]
            e = {c: [A[r][f'{b}_{c}']['vote_te'], A[r][f'{b}_{c}']['vote_et']].count('english') for c in 'ABC'}
            M[k] += [e['B'] / 2, (2 - e['C']) / 2, 1, e['A'] == 2, e['A'] == 1, e['A'] == 0]
        return M
    M0 = mat(0)
    for r in R:
        M = mat(r); n = M[:, 2].sum(); bw = W @ M[:, 2]
        row = dict(judge=j, ratio=r, pairs=int(n), items=len(items))
        for name, col in (('stable_en', 3), ('order', 4), ('stable_tgt', 5), ('B', 0), ('C', 1)):
            bs = (W @ M[:, col]) / bw; row[name] = M[:, col].sum() / n; row[name + '_lo'], row[name + '_hi'] = np.percentile(bs, [2.5, 97.5])
        for name, col in (('Bgap', 0), ('Cgap', 1)):
            bs = (W @ M[:, col] - W @ M0[:, col]) / bw; row[name] = (M[:, col].sum() - M0[:, col].sum()) / n
            row[name + '_lo'], row[name + '_hi'] = np.percentile(bs, [2.5, 97.5])
        out.append(row)
with open('runs/ratio_sweep/ratio_final.csv', 'w') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(f"{r['judge']:13s} {r['ratio']:3d} n={r['pairs']:3d} items={r['items']}  EN {r['stable_en']*100:4.1f}% [{r['stable_en_lo']*100:.1f},{r['stable_en_hi']*100:.1f}] ord {r['order']*100:4.1f}%  B {r['B']:.3f}  gapB {r['Bgap']:+.3f} [{r['Bgap_lo']:+.3f},{r['Bgap_hi']:+.3f}]  C {r['C']:.3f} gapC {r['Cgap']:+.3f} [{r['Cgap_lo']:+.3f},{r['Cgap_hi']:+.3f}]")
