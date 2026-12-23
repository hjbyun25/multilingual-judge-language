"""Per-rater sensitivity of the quality cost on human-confirmed B pairs (Appendix I).

The human checks use three raters per language with limited content agreement. This script
measures how much the estimated loss depends on the majority labels.

For Korean and Chinese separately, the confirmed set of B pairs is redefined five ways and the
judge loss (same-language accuracy minus accuracy on B on the same items, pooled over judges, as in
Table 23, so a positive value is a loss) is
recomputed on both footings with a 95% item-bootstrap interval (10,000 draws):
  majority      the paper's definition: content majority 'chosen' and meaning majority kept
  rater k       rater k alone labels content 'chosen' (meaning majority kept), k = 1, 2, 3
  drop rater k  the two other raters both label content 'chosen' (meaning majority kept)
  unanimous     all three raters label content 'chosen' (meaning majority kept)
Judges and record files follow analyze_human_csv.py (Korean) and analyze_zh.py (Chinese).
The annotation CSVs and judgment records are not released, so this runs where they are kept.

    python3 src/extra/rater_sensitivity.py \
        --ko data/human_check_annotations.csv --zh data/zh_annotations.csv --runs runs \
        > runs/RATER_SENSITIVITY.txt
"""
import argparse, csv, collections, json, os
import numpy as np

J = ['qwen2.5-32b', 'gemma3-27b', 'llama3.3-70b-fp8', 'gpt-oss-120b', 'gemini-2.5-flash', 'claude-haiku-4.5']
B_DRAWS = int(os.environ.get("N_BOOT", 10000))


def majority(vals):
    c = collections.Counter(v for v in vals if v is not None)
    if not c:
        return None
    top, n = c.most_common(1)[0]
    return top if n > len(vals) / 2 else 'split'


def kept(v):
    return None if v is None else 'kept' if v in ('same', 'minor') else 'changed'


def read_ann(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    raters = sorted({r['rater'] for r in rows})
    lab = collections.defaultdict(dict)
    cond = {}
    for r in rows:
        lab[r['item_id']][r['rater']] = dict(content=r.get('content') or None, meaning=r.get('meaning') or None)
        cond[r['item_id']] = r['condition']
    return raters, lab, cond


def confirmed_sets(raters, lab, cond):
    B = [i for i in lab if cond[i] == 'B' and all(k in lab[i] for k in raters)]
    mk = {i: majority([kept(lab[i][k]['meaning']) for k in raters]) for i in B}
    base = [i for i in B if mk[i] == 'kept']
    c = lambda i, k: lab[i][k]['content'] == 'chosen'
    sets = {'majority': [i for i in base if majority([lab[i][k]['content'] for k in raters]) == 'chosen']}
    for n, k in enumerate(raters, 1):
        sets[f'rater {n}'] = [i for i in base if c(i, k)]
    for n, k in enumerate(raters, 1):
        others = [x for x in raters if x != k]
        sets[f'drop rater {n}'] = [i for i in base if all(c(i, x) for x in others)]
    sets['unanimous'] = [i for i in base if all(c(i, k) for k in raters)]
    return sets


def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]


def ko_records(runs, items):
    """(judge, item) -> (B both, S both, B cons or None, S cons or None)."""
    T = {}
    for j in J:
        recs = {r['id']: r for r in load(f'{runs}/judges/audit_{j}.jsonl')}
        recs.update({r['id']: r for r in load(f'{runs}/debias/audit_{j}-m0s.jsonl')})
        for it in items:
            rb, rs = recs.get(f'ko_{it}_B'), recs.get(f'ko_{it}_S')
            if not (rb and rs):
                continue
            ok = lambda r: all(v in ('english', 'target') for v in (r.get('vote_te'), r.get('vote_et')))
            bb = [rb['vote_te'], rb['vote_et']].count('english') / 2 if ok(rb) else None
            sb = [rs['vote_te'], rs['vote_et']].count('english') / 2 if ok(rs) else None
            bc = float(rb['prefers'] == 'english') if rb.get('consistent') and rb.get('prefers') is not None else None
            sc = float(rs['prefers'] == 'english') if rs.get('consistent') and rs.get('prefers') is not None else None
            T[(j, it)] = (bb, sb, bc, sc)
    return T


def zh_records(runs, items):
    T = {}
    for j in J:
        fb, fs = f'{runs}/judges/audit_{j}.jsonl', f'{runs}/mrb22/raw_{j}.jsonl'
        if not (os.path.exists(fb) and os.path.exists(fs)):
            print(f'   [skip] zh {j}: no same-language record')
            continue
        rb = {r['id']: r for r in load(fb)}
        rs = {r['key']: r for r in load(fs)}
        for i in items:
            b, s = rb.get(f'zh_{i}_B'), rs.get(f'zh_{i}')
            if not (b and s):
                continue
            bok = all(v in ('english', 'target') for v in (b.get('vote_te'), b.get('vote_et')))
            sok = all(v in ('chosen', 'rejected') for v in (s.get('vote_cr'), s.get('vote_rc')))
            bb = [b['vote_te'], b['vote_et']].count('english') / 2 if bok else None
            sb = [s['vote_cr'], s['vote_rc']].count('chosen') / 2 if sok else None
            bc = float(b.get('prefers') == 'english') if b.get('consistent') and b.get('prefers') is not None else None
            sc = float(bool(s.get('correct'))) if s.get('consistent') else None
            T[(j, i)] = (bb, sb, bc, sc)
    return T


def loss(T, sel, footing):
    ib, is_ = (0, 1) if footing == 'both' else (2, 3)
    b = [T[(j, i)][ib] for j in J for i in sel if (j, i) in T and T[(j, i)][ib] is not None]
    s = [T[(j, i)][is_] for j in J for i in sel if (j, i) in T and T[(j, i)][is_] is not None]
    if not b or not s:
        return float('nan'), 0
    return float(np.mean(s) - np.mean(b)), len(b)


def run(lang, raters, lab, cond, T):
    sets = confirmed_sets(raters, lab, cond)
    print(f'\n===== {lang}: raters {len(raters)}, B pairs {sum(cond[i] == "B" for i in lab)} =====')
    print(f"{'definition':14s}{'pairs':>6}   {'both-orders loss':>34}   {'order-consistent loss':>34}")
    rng = np.random.default_rng(20261125)
    res = {}
    for name, sel in sets.items():
        line = f'{name:14s}{len(sel):>6}'
        for footing in ('both', 'cons'):
            pt, n = loss(T, sel, footing)
            if not sel or pt != pt:
                line += f"   {'n/a':>34}"; continue
            bs = []
            for _ in range(B_DRAWS):
                smp = list(rng.choice(sel, len(sel), replace=True))
                v, _ = loss(T, smp, footing)
                if v == v:
                    bs.append(v)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            mark = ' *' if lo > 0 else '  '
            line += f'   {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{mark} (n={n:4d})'
            res[(name, footing)] = (pt, lo, hi)
        print(line)
    for footing in ('both', 'cons'):
        v = [res[(k, footing)] for k in sets if (k, footing) in res]
        pos = sum(p > 0 for p, _, _ in v); excl = sum(l > 0 for _, l, _ in v)
        print(f'   {footing}: loss positive in {pos}/{len(v)} definitions, interval above zero in {excl}/{len(v)}; '
              f'range {min(p for p, _, _ in v):+.3f} to {max(p for p, _, _ in v):+.3f}')
    print('   (* = 95% interval entirely above zero; the majority rows should reproduce Table 23)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ko'); ap.add_argument('--zh'); ap.add_argument('--runs', default='runs')
    a = ap.parse_args()
    print(__doc__.split('\n\n')[0])
    print(f'judges: {", ".join(J)}   bootstrap draws {B_DRAWS}')
    if a.ko:
        raters, lab, cond = read_ann(a.ko)
        T = ko_records(a.runs, [i for i in lab if cond[i] == 'B'])
        run('Korean', raters, lab, cond, T)
    if a.zh:
        raters, lab, cond = read_ann(a.zh)
        T = zh_records(a.runs, [i for i in lab if cond[i] == 'B'])
        run('Chinese', raters, lab, cond, T)


if __name__ == '__main__':
    main()
