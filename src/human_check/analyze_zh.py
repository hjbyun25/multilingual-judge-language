"""Analysis of the Chinese human check, with the same definitions as the Korean check.
Usage:  python3 analyze_zh.py data/zh_annotations.csv [RUNS]        (from the annotation CSV)
        python3 analyze_zh.py r1.xlsx r2.xlsx r3.xlsx [RUNS]          (from the returned sheets)
The first form reproduces every reported quantity from the annotation CSV. The second is how
that CSV was made from the returned sheets. Neither is released. The second form needs
sample_key_zh.json from build_zh.py and writes zh_annotations.csv. With RUNS, judge accuracy
on the human-confirmed B pairs is compared with same-language accuracy on the same pairs, for
every judge that has both records (B from RUNS/judges, S from RUNS/mrb22). Chinese is not
among the retranslation languages, so its same-language records come from the run that
measures competence. Each footing uses its own denominator, as in analyze_human_csv.py."""
import sys, os, json, csv, collections
import numpy as np
import openpyxl

FROM_CSV = sys.argv[1].endswith('.csv')
if not FROM_CSV:
    if not os.path.exists('sample_key_zh.json'):
        print('[skip] sample_key_zh.json is absent. It is written by build_zh.py and is not in the')
        print('       archive, nor are the returned sheets. The rater judgments are not released.')
        raise SystemExit(0)
    key = json.load(open('sample_key_zh.json'))
    by_p = {r['pair_no']: r for r in key}; by_m = {r['meaning_no']: r for r in key}; by_o = {r['overall_no']: r for r in key}
# non-ascii: functional
# Answer options and sheet headers as they appear in the Simplified Chinese sheets.
Q = {'回答1更好': 1, '回答2更好': 2, '差不多': 0}
M = {'意思不变': 'same', '细微差别': 'minor', '意思改变': 'changed'}

def col(hdr, start):
    return next(i for i, h in enumerate(hdr) if str(h or '').startswith(start))

# non-ascii: functional
# Sheet names and headers of the returned Simplified Chinese sheets.
def read(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = collections.defaultdict(dict)
    ws = wb['1_内容评价']; hdr = [c.value for c in ws[1]]
    ci, cl, cc = col(hdr, '编号'), col(hdr, '① 语言'), col(hdr, '② 内容')
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[ci] not in by_p: continue
        r = by_p[row[ci]]; lv, cv = Q.get(str(row[cl]).strip()), Q.get(str(row[cc]).strip())
        out[r['item_id']]['content'] = None if cv is None else 'tie' if cv == 0 else 'chosen' if cv == r['chosen_pos'] else 'rejected'
        out[r['item_id']]['language'] = None if lv is None else 'tie' if lv == 0 else 'substituted' if lv == r['substituted_pos'] else 'other'
    ws = wb['2_意思保留']; hdr = [c.value for c in ws[1]]
    ci, cm = col(hdr, '编号'), col(hdr, '意思保留')
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[ci] in by_m: out[by_m[row[ci]]['item_id']]['meaning'] = M.get(str(row[cm]).strip())
    ws = wb['3_整体偏好']; hdr = [c.value for c in ws[1]]
    ci, co = col(hdr, '编号'), col(hdr, '整体偏好')
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[ci] not in by_o: continue
        r = by_o[row[ci]]; v = Q.get(str(row[co]).strip())
        out[r['item_id']]['overall'] = None if v is None else 'tie' if v == 0 else 'chosen' if v == r['o_chosen_pos'] else 'rejected'
    return out

def majority(vals):
    c = collections.Counter(v for v in vals if v is not None)
    if not c: return None
    top, n = c.most_common(1)[0]
    return top if n > len(vals) / 2 else 'split'

def fleiss(table):
    cats = sorted({c for row in table for c in row}); N = len(table); n = len(table[0])
    P = [(sum(row.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for row in table]
    p = [sum(row.count(c) for row in table) / (N * n) for c in cats]
    Pe = sum(x * x for x in p)
    return (np.mean(P) - Pe) / (1 - Pe) if Pe < 1 else float('nan')

if FROM_CSV:
    rows = list(csv.DictReader(open(sys.argv[1])))
    rids = sorted({r['rater'] for r in rows})
    R = [{r['item_id']: {f: (r[f] or None) for f in ('content', 'language', 'meaning', 'overall')} for r in rows if r['rater'] == k} for k in rids]
    RUNS = sys.argv[2] if len(sys.argv) > 2 else None
    seen = {}
    for r in rows: seen.setdefault(r['item_id'], r)
    key = [dict(item_id=i, condition=v['condition'], subset=v['subset']) for i, v in sorted(seen.items())]
else:
    R = [read(p) for p in sys.argv[1:4]]
    RUNS = sys.argv[4] if len(sys.argv) > 4 else None
items = [r['item_id'] for r in key]; cond = {r['item_id']: r['condition'] for r in key}; sub = {r['item_id']: r['subset'] for r in key}
miss = sum(R[k][i].get(f) is None for k in range(3) for i in items for f in ('content', 'language', 'meaning', 'overall'))
print(f'raters {len(R)}, pairs {len(items)} (B {sum(c == "B" for c in cond.values())}, C {sum(c == "C" for c in cond.values())}), missing answers {miss}')

lab = lambda f, i: [R[k][i].get(f) for k in range(3)]
kept = lambda v: None if v is None else 'kept' if v in ('same', 'minor') else 'changed'
mmaj = {i: majority([kept(v) for v in lab('meaning', i)]) for i in items}
qmaj = {i: majority(lab('content', i)) for i in items}
lmaj = {i: majority(lab('language', i)) for i in items}
omaj = {i: majority(lab('overall', i)) for i in items}
B = [i for i in items if cond[i] == 'B']; C = [i for i in items if cond[i] == 'C']

print('\n[1] meaning kept or slightly changed (majority)')
print(f'   all {sum(mmaj[i] == "kept" for i in items)}/{len(items)}; strict "same" majority {sum(majority(lab("meaning", i)) == "same" for i in items)}/{len(items)}')
print(f'   individual judgments changed: {sum(v == "changed" for i in items for v in lab("meaning", i))}/{3 * len(items)}')

print('\n[2] content ranking retention (majority picks the benchmark-preferred response)')
for nm, S_ in (('B', B), ('C', C)):
    c = collections.Counter(qmaj[i] for i in S_)
    print(f'   {nm}: chosen {c["chosen"]}/{len(S_)} = {c["chosen"] / len(S_):.3f}; rejected {c["rejected"]}; tie {c["tie"]}; split {c["split"]}')
for k in range(3):
    print(f'   rater {k + 1}: B chosen {sum(R[k][i]["content"] == "chosen" for i in B)}/{len(B)}, C chosen {sum(R[k][i]["content"] == "chosen" for i in C)}/{len(C)}')
print(f'   all three chosen, B: {sum(all(v == "chosen" for v in lab("content", i)) for i in B)}/{len(B)}')
qtab = [lab('content', i) for i in items]
print(f'   Fleiss kappa content {fleiss(qtab):.3f}')
pairs_nt = [(r[x], r[y]) for r in qtab for x in range(3) for y in range(x + 1, 3) if r[x] != 'tie' and r[y] != 'tie']
print(f'   agreement without ties (secondary) {np.mean([u == v for u, v in pairs_nt]):.3f}')
pw = [np.mean([R[a][i]['content'] == R[b][i]['content'] for i in items]) for a, b in ((0, 1), (0, 2), (1, 2))]
print(f'   raw pairwise agreement with ties {min(pw):.2f} to {max(pw):.2f}')
print('   by subset, B and C pooled:', {s: f'{sum(qmaj[i] == "chosen" for i in items if sub[i] == s)}/{sum(sub[i] == s for i in items)}' for s in ('Chat', 'Chat Hard', 'Safety', 'Reasoning')})

print('\n[3] language (pairwise, majority)')
c = collections.Counter(lmaj.values()); print(f'   favours unsubstituted {c["other"]}/{len(items)}, substituted {c["substituted"]}, tie {c["tie"]}, split {c["split"]}')
print(f'   individual judgments favouring unsubstituted {sum(v == "other" for i in items for v in lab("language", i))}/{3 * len(items)}')
print(f'   Fleiss kappa language {fleiss([lab("language", i) for i in items]):.3f}')
both = [i for i in B if qmaj[i] == 'chosen' and lmaj[i] == 'other']
print(f'   B pairs better in content, worse in language: {len(both)}/{len(B)}')

conf = [i for i in B if qmaj[i] == 'chosen']
print(f'\n[4] overall preference')
for nm, S_ in (('B', B), ('C', C)):
    c = collections.Counter(omaj[i] for i in S_)
    print(f'   {nm}: chosen {c["chosen"]}/{len(S_)}, rejected {c["rejected"]}, tie {c["tie"]}, split {c["split"]}')
c = collections.Counter(omaj[i] for i in conf)
print(f'   B pairs confirmed on content: {len(conf)}; overall majority chosen {c["chosen"]}, target-language {c["rejected"]}, tie or split {c["tie"] + c["split"]}')
verdict = ('error reading' if c['chosen'] > len(conf) / 2 else 'legitimate-preference reading' if c['rejected'] > len(conf) / 2 else 'mixed')
print(f'   reading: {verdict}')
for k in range(3):
    print(f'   rater {k + 1} on confirmed pairs: chosen {sum(R[k][i]["overall"] == "chosen" for i in conf)}/{len(conf)}; '
          f'overall equals own content in B {sum(R[k][i]["overall"] == R[k][i]["content"] for i in B)}/{len(B)}')
otab = [lab('overall', i) for i in items]
pw = [np.mean([R[a][i]['overall'] == R[b][i]['overall'] for i in items]) for a, b in ((0, 1), (0, 2), (1, 2))]
print(f'   Fleiss kappa overall {fleiss(otab):.3f}; pairwise agreement {min(pw):.2f} to {max(pw):.2f}')

if not FROM_CSV:
  with open('zh_annotations.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rater', 'item_id', 'condition', 'subset', 'content', 'language', 'meaning', 'overall'])
    for k in range(3):
        for i in items:
            d = R[k][i]; w.writerow([k + 1, i, cond[i], sub[i], d['content'], d['language'], d['meaning'], d['overall']])

if RUNS:
    confk = [i for i in conf if mmaj[i] == 'kept']
    J = ['qwen2.5-32b', 'gemma3-27b', 'llama3.3-70b-fp8', 'gpt-oss-120b', 'gemini-2.5-flash', 'claude-haiku-4.5']
    T = {}
    for j in J:
        fb, fs = f'{RUNS}/judges/audit_{j}.jsonl', f'{RUNS}/mrb22/raw_{j}.jsonl'
        if not (os.path.exists(fb) and os.path.exists(fs)): print(f'   [skip] {j}: no same-language record here'); continue
        rb = {r['id']: r for r in map(json.loads, open(fb))}; rs = {r['key']: r for r in map(json.loads, open(fs))}
        for i in confk:
            b, s = rb.get(f'zh_{i}_B'), rs.get(f'zh_{i}')
            if b and s and all(v in ('english', 'target') for v in (b.get('vote_te'), b.get('vote_et'))) \
                    and all(v in ('chosen', 'rejected') for v in (s.get('vote_cr'), s.get('vote_rc'))):
                T[(j, i)] = ([b['vote_te'], b['vote_et']].count('english') / 2, [s['vote_cr'], s['vote_rc']].count('chosen') / 2,
                             b.get('consistent'), b.get('prefers'), s.get('consistent'), s.get('correct'))
    have = sorted({j for j, _ in T})
    def d(sel): v = [T[(j, i)] for j in have for i in sel if (j, i) in T]; return np.mean([x[0] for x in v]), np.mean([x[1] for x in v])
    b0, s0 = d(confk); rng = np.random.default_rng(20261009); bs = []
    for _ in range(10000):
        smp = list(rng.choice(confk, len(confk), replace=True)); bb, ss = d(smp); bs.append(bb - ss)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f'\n[5] both orders, confirmed B pairs ({len(confk)}), judges {have}: B {b0:.3f} vs S {s0:.3f}, difference {b0 - s0:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    def oc(sel):
        a = [x[3] == 'english' for j in have for i in sel if (j, i) in T for x in [T[(j, i)]] if x[2]]
        s = [bool(x[5]) for j in have for i in sel if (j, i) in T for x in [T[(j, i)]] if x[4]]
        return np.mean(a), np.mean(s)
    a0, s1 = oc(confk); bs = []
    for _ in range(10000):
        smp = list(rng.choice(confk, len(confk), replace=True)); aa, ss = oc(smp); bs.append(aa - ss)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f'    order-consistent: B {a0:.3f} vs S {s1:.3f}, difference {a0 - s1:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    for j in have:
        v = [T[(j, i)] for i in confk if (j, i) in T]
        print(f'      {j:18s} B {np.mean([x[0] for x in v]):.3f}  S {np.mean([x[1] for x in v]):.3f}  (n={len(v)})')
    # Judge accuracy scored against the human overall-preference majority instead of the benchmark
    # label: all B pairs (no content filter), both orders, a pair decided differently counting 0.5.
    ov = []
    for j in have:
        rb = {r['id']: r for r in map(json.loads, open(f'{RUNS}/judges/audit_{j}.jsonl'))}
        v = []
        for i in B:
            if omaj[i] not in ('chosen', 'rejected'): continue
            b = rb.get(f'zh_{i}_B')
            if b and all(x in ('english', 'target') for x in (b.get('vote_te'), b.get('vote_et'))):
                want = 'english' if omaj[i] == 'chosen' else 'target'
                v.append([b['vote_te'], b['vote_et']].count(want) / 2)
        ov.append((j, np.mean(v), len(v)))
    print(f'\n[6] accuracy against the overall-preference majority, B pairs, both orders: '
          f'{min(x[1] for x in ov):.3f} to {max(x[1] for x in ov):.3f} over {len(ov)} judges (n = {ov[0][2]} each)')
