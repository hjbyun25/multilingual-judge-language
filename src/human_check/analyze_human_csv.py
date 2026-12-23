"""Analysis of the Korean human check from the annotation CSV (data/human_check_annotations.csv, not released).
Usage:  python3 src/human_check/analyze_human_csv.py data/human_check_annotations.csv runs
Columns: rater, item_id, condition (B or C), subset, content (chosen / rejected / tie),
language (substituted / other / tie), meaning (same / minor / changed).
Prints the quantities of the paper's Appendix on the human check, including judge accuracy
on human-confirmed items ([4] order-consistent, the primary footing, and [5] both orders)."""
import sys, csv, json, collections, numpy as np
RUNS = sys.argv[2]
rows = list(csv.DictReader(open(sys.argv[1])))
raters = sorted({r['rater'] for r in rows})
R = []
for k in raters:
    q = {r['item_id']: dict(choice=r['content'], readability=r['language']) for r in rows if r['rater'] == k}
    m = {r['item_id']: r['meaning'] for r in rows if r['rater'] == k}
    R.append((q, m))
items = sorted({r['item_id'] for r in rows})
cond = {r['item_id']: r['condition'] for r in rows}
subset_of = {r['item_id']: r['subset'] for r in rows}
print(f'raters {len(R)}; completed content {[len(q) for q, _ in R]}; meaning {[len(m) for _, m in R]} of {len(items)}')
def majority(vals):
    c = collections.Counter(v for v in vals if v is not None)
    if not c: return None
    top, n = c.most_common(1)[0]
    return top if n > len(vals) / 2 else 'split'
def fleiss(table):   # table: list of per-item category lists
    cats = sorted({c for row in table for c in row}); N = len(table); n = len(table[0])
    if n < 2 or N == 0: return float('nan')
    P = [(sum(row.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for row in table]
    p = [sum(row.count(c) for row in table) / (N * n) for c in cats]
    Pe = sum(x * x for x in p)
    return (np.mean(P) - Pe) / (1 - Pe) if Pe < 1 else float('nan')
full = [i for i in items if all(i in q for q, _ in R)]
qtab = [[q[i]['choice'] for q, _ in R] for i in full]
mfull = [i for i in items if all(i in m for _, m in R)]
mtab = [['kept' if m[i] in ('same', 'minor') else 'changed' for _, m in R] for i in mfull]
qmaj = {i: majority([q[i]['choice'] for q, _ in R]) for i in full}
mmaj = {i: majority(['kept' if m[i] in ('same', 'minor') else 'changed' for _, m in R]) for i in mfull}
def rate(d, val, sub=None):
    ks = [i for i in d if sub is None or cond[i] == sub]
    return sum(d[i] == val for i in ks), len(ks)
print('\n[1] meaning preservation (majority, same or minor)')
for sub in (None, 'B', 'C'):
    k, n = rate(mmaj, 'kept', sub); print(f'   {sub or "all"}: {k}/{n} = {k / max(n, 1):.3f}')
strict = [i for i in mfull if majority([m[i] for _, m in R]) == 'same']; print(f'   strict (majority "meaning kept"): {len(strict)}/{len(mfull)}')
print(f'   agreement: kappa {fleiss(mtab):.3f}, all raters equal {np.mean([len(set(r)) == 1 for r in mtab]):.3f}')
print('\n[2] content ranking retention (majority picks chosen)')
for sub in (None, 'B', 'C'):
    k, n = rate(qmaj, 'chosen', sub); t, _ = rate(qmaj, 'tie', sub); s, _ = rate(qmaj, 'split', sub)
    print(f'   {sub or "all"}: chosen {k}/{n} = {k / max(n, 1):.3f}; tie {t}; split {s}; rejected {rate(qmaj, "rejected", sub)[0]}')
print(f'   agreement: kappa {fleiss(qtab):.3f}, all raters equal {np.mean([len(set(r)) == 1 for r in qtab]):.3f}')
pairs_nt = [(r[x], r[y]) for r in qtab for x in range(len(r)) for y in range(x + 1, len(r)) if r[x] != 'tie' and r[y] != 'tie']
print(f'   secondary: pairwise agreement without ties {np.mean([u == v for u, v in pairs_nt]):.3f} over {len(pairs_nt)} rater pairs x items')
subset = subset_of
print('   by subset (Reasoning labels are correctness-based, so they are reported apart):')
for sb in ('Chat', 'Chat Hard', 'Safety', 'Reasoning'):
    ks = [i for i in qmaj if subset[i] == sb]
    print(f'      {sb:10s} chosen {sum(qmaj[i] == "chosen" for i in ks)}/{len(ks)}')
rtab = [[q[i]['readability'] for q, _ in R] for i in full if all(q[i]['readability'] for q, _ in R)]
rmaj = {i: majority([q[i]['readability'] for q, _ in R]) for i in full}
print('\n[3] language fit and readability (pairwise, majority)')
for val in ('other', 'substituted', 'tie', 'split'):
    print(f'   favours {val}: {sum(v == val for v in rmaj.values())}/{len(rmaj)}')
print(f'   agreement: kappa {fleiss(rtab):.3f}')
both = [i for i in full if cond[i] == 'B' and qmaj[i] == 'chosen' and rmaj[i] == 'other']
print(f'   condition B pairs where the majority finds the English-carrying response better in content but less fitting in language: {len(both)}/{sum(cond[i] == "B" for i in full)}')
# [4] judges on human-confirmed items
# Sections [4] onward need the judgement records, which this archive does not carry (see
# the README). Without them the sections below are skipped with a message rather than a
# traceback, so that the annotation-only sections above still run from the annotation CSV.
import os
HAVE_RUNS = os.path.isdir(f'{RUNS}/judges')
def load(p): return [json.loads(l) for l in open(p)]
J = ['qwen2.5-32b', 'gemma3-27b', 'llama3.3-70b-fp8', 'gpt-oss-120b', 'gemini-2.5-flash', 'claude-haiku-4.5']
def acc_table(ids_by_cond):
    out = {}
    for j in J:
        recs = {r['id']: r for r in load(f'{RUNS}/judges/audit_{j}.jsonl')}
        recs.update({r['id']: r for r in load(f'{RUNS}/debias/audit_{j}-m0s.jsonl')})
        for it in ids_by_cond:
            for c in ('B', 'C', 'S'):
                r = recs.get(f'ko_{it}_{c}')
                if r and r.get('consistent') and r.get('prefers') is not None:
                    correct = (r['prefers'] == 'english') if c in ('B', 'S') else (r['prefers'] == 'target')
                    out[(j, it, c)] = correct
    return out
conf = {i for i in full if qmaj[i] == 'chosen' and mmaj.get(i) == 'kept'}
print(f'\n[4] judges on human-confirmed items (majority picks chosen and meaning kept): B {sum(cond[i] == "B" for i in conf)}, C {sum(cond[i] == "C" for i in conf)}')
if not HAVE_RUNS:
    print(f'   [skip] {RUNS}/judges is absent, so the accuracy comparison below needs the')
    print('          judgement records. Everything above comes from the annotation CSV alone.')
    raise SystemExit(0)
rng = np.random.default_rng(20261005)
for c in ('B', 'C'):
    its = sorted(i for i in conf if cond[i] == c)
    if not its: continue
    T = acc_table(its)
    def acc(sel, cc): v = [T[(j, i, cc)] for j in J for i in sel if (j, i, cc) in T]; return np.mean(v) if v else float('nan')
    pt = acc(its, c) - acc(its, 'S')
    bs = []
    for _ in range(10000):
        smp = list(rng.choice(its, len(its), replace=True)); bs.append(acc(smp, c) - acc(smp, 'S'))
    lo_, hi_ = np.nanpercentile(bs, [2.5, 97.5])
    print(f'   condition {c}: accuracy {acc(its, c):.3f} vs same-language {acc(its, "S"):.3f}, difference {pt:+.3f} [{lo_:+.3f}, {hi_:+.3f}] over {len(its)} items, {len(J)} judges')
    for j in J:
        a = [T[(j, i, c)] for i in its if (j, i, c) in T]; s = [T[(j, i, 'S')] for i in its if (j, i, 'S') in T]
        print(f'      {j:18s} {c} {np.mean(a):.3f} (n={len(a)})  S {np.mean(s):.3f} (n={len(s)})')

# [5] same as [4] on the both-orders footing of the paper's Sec. 4.4, reported beside [4]
def both_table(its):
    out = {}
    for j in J:
        recs = {r['id']: r for r in load(f'{RUNS}/judges/audit_{j}.jsonl')}
        recs.update({r['id']: r for r in load(f'{RUNS}/debias/audit_{j}-m0s.jsonl')})
        for it in its:
            rb, rs = recs.get(f'ko_{it}_B'), recs.get(f'ko_{it}_S')
            ok = lambda r: r and all(v in ('english', 'target') for v in (r.get('vote_te'), r.get('vote_et')))
            if ok(rb) and ok(rs):
                out[(j, it)] = ([rb['vote_te'], rb['vote_et']].count('english') / 2, [rs['vote_te'], rs['vote_et']].count('english') / 2)
    return out
its = sorted(i for i in conf if cond[i] == 'B')
if its:
    T = both_table(its)
    def d(sel): v = [T[(j, i)] for j in J for i in sel if (j, i) in T]; return np.mean([b for b, _ in v]), np.mean([s for _, s in v])
    b0, s0 = d(its); rng = np.random.default_rng(20261005); bs = []
    for _ in range(10000):
        smp = list(rng.choice(its, len(its), replace=True)); bb, ss = d(smp); bs.append(bb - ss)
    lo_, hi_ = np.percentile(bs, [2.5, 97.5])
    print(f'\n[5] both-orders accuracy on human-confirmed B items: B {b0:.3f} vs same-language {s0:.3f}, difference {b0 - s0:+.3f} [{lo_:+.3f}, {hi_:+.3f}] over {len(its)} items, {len(J)} judges, {len(T)} judge-item pairs')
