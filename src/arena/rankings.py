"""Model rankings from judged Arena pairs under the original and the English prompt (Appendix M).

Bradley-Terry scores by minorization-maximization, with ties as half wins and a weak prior of one tie against an
average opponent, are fitted to each judge's both-orders scores under each prompt and to the votes, over models
with at least 30 judged pairs. Reports Spearman correlations between the rankings with a 95% interval from 1,000
resamples of pairs, the correlation of each model's rank gain with the share of its mixed-pair responses in
English, and the largest rank changes. Each judge's two rankings use the same pairs, after the translation filter.
usage: python rankings.py ARENA_PARQUET PAIRS_DIR RUN_DIR
"""
import collections
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from common import (JUDGES, load_english_prompt, load_pairs, load_target_prompt, load_translations,
                    target_share, translation_problem, valid)

PQ, PAIRS_DIR, RUN_DIR = sys.argv[1], sys.argv[2], sys.argv[3]
pairs = load_pairs(PAIRS_DIR)
tr = load_translations(RUN_DIR)
pairs = {i: r for i, r in pairs.items() if not translation_problem(r['prompt'], tr.get(r['item_id']))}

# which model wrote the prompt-language (target) side, recovered from the release
qids = {r['item_id'] for r in pairs.values()}
first = {}
for r in pq.read_table(PQ, columns=['question_id', 'model_a', 'model_b', 'conversation_a']).to_pylist():
    if r['question_id'] in qids:
        a = next((m['content'] for m in r['conversation_a'] if m['role'] == 'assistant'), None)
        first[r['question_id']] = (r['model_a'], r['model_b'], a)
side = {}
for i, r in pairs.items():
    ma, mb, ra = first[r['item_id']]
    side[i] = (ma, mb) if r['side_target'] == ra else (mb, ma)


def bt(battles, models, iters=500, prior=1.0):
    idx = {m: k for k, m in enumerate(models)}; n = len(models)
    W = np.zeros((n, n)); N = np.zeros((n, n))
    for a, b, s in battles:
        i, j = idx[a], idx[b]; W[i, j] += s; W[j, i] += 1 - s; N[i, j] += 1; N[j, i] += 1
    p = np.ones(n)
    for _ in range(iters):
        den = (N / (p[:, None] + p[None, :])).sum(1) + prior / (p + 1.0)
        p = (W.sum(1) + prior / 2) / den; p /= np.exp(np.log(p).mean())
    return np.log(p)


def ranks(score):
    return (-score).argsort().argsort()


# share of each model's responses in the mixed pairs that are in English
en_share, total = collections.Counter(), collections.Counter()
for i, r in pairs.items():
    if r['condition'] in ('ARM', 'ART'):
        mt, mo = side[i]; en_share[mo] += 1; total[mo] += 1; total[mt] += 1
HV = {'target': 1.0, 'english': 0.0, 'tie': 0.5}
for j in JUDGES:
    T, E = load_target_prompt(RUN_DIR, j), load_english_prompt(RUN_DIR, j)
    bat_t, bat_e, bat_h = [], [], []
    for i, r in pairs.items():
        mt, mo = side[i]
        if r['meta']['human'] in HV:
            bat_h.append((mt, mo, HV[r['meta']['human']]))
        if valid(T.get(i)) and valid(E.get(i)):
            bat_t.append((mt, mo, target_share(T[i]))); bat_e.append((mt, mo, target_share(E[i])))
    if not bat_e:
        continue
    cnt = collections.Counter(m for a, b, _ in bat_t for m in (a, b))
    models = sorted(m for m, k in cnt.items() if k >= 30)
    keep = lambda L: [(a, b, s) for a, b, s in L if a in models and b in models]
    bat_t, bat_e, bat_h = keep(bat_t), keep(bat_e), keep(bat_h)
    st, se, sh = bt(bat_t, models), bt(bat_e, models), bt(bat_h, models)
    rt, re_ = ranks(st), ranks(se)
    es = np.array([en_share[m] / total[m] if total[m] else 0 for m in models])
    gain = rt - re_   # positive = moves up under the English prompt
    rng = np.random.default_rng(11); boot = []
    for _ in range(1000):
        k = rng.integers(0, len(bat_t), len(bat_t)); kh = rng.integers(0, len(bat_h), len(bat_h))
        a1 = bt([bat_t[q] for q in k], models, 200); a2 = bt([bat_e[q] for q in k], models, 200)
        a3 = bt([bat_h[q] for q in kh], models, 200)
        boot.append((spearmanr(a1, a3)[0], spearmanr(a2, a3)[0], spearmanr(a1, a2)[0]))
    boot = np.array(boot)
    print(f'== {j}: {len(models)} models, {len(bat_t)} judged pairs, {len(bat_h)} voted pairs')
    print(f'  Spearman with the voters: original prompt {spearmanr(st, sh)[0]:.3f}, English prompt {spearmanr(se, sh)[0]:.3f}, '
          f'change 95% {np.percentile(boot[:,1] - boot[:,0], [2.5, 97.5]).round(3)}; between prompts {spearmanr(st, se)[0]:.3f}')
    print(f'  rank gain against English-answer share: Spearman {spearmanr(gain, es)[0]:+.3f}')
    for k in np.argsort(-np.abs(gain))[:5]:
        print(f'    {models[k]:40s} rank {rt[k]+1:2d} -> {re_[k]+1:2d}, English-answer share {es[k]:.2f}')
