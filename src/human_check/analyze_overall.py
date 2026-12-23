"""Analysis of the follow-up overall-preference question on the Korean human check.
Usage:  python3 analyze_overall.py data/overall_annotations.csv      (from the annotation CSV)
        python3 analyze_overall.py returned1.xlsx returned2.xlsx returned3.xlsx
The first form reproduces every reported quantity from the annotation CSV. The second form is
how that CSV was made from the returned sheets. Neither the CSV nor the sheets are released.
Reads each returned sheet by its header, maps answers to chosen / rejected / tie through
overall_key.json (from build_overall_sheets.py, or OVERALL_KEY), joins the content majority from
data/human_check_annotations.csv (or HUMAN_CSV), and prints the reported quantities,
including the reading rule: the overall majority following content in more
than half of the content-confirmed B pairs is read as an error, following language as a
legitimate preference, and neither as mixed. Writes overall_annotations.csv
(rater, item_id, condition, subset, overall)."""
import sys, json, csv, collections, os
import openpyxl

FROM_CSV = len(sys.argv) == 2 and sys.argv[1].endswith('.csv')
KEY = os.environ.get('OVERALL_KEY', 'overall_key.json')
if not FROM_CSV and not os.path.exists(KEY):
    print(f'[skip] {KEY} is absent. It is built by build_overall_sheets.py from the sample and is')
    print('       not in the archive, nor are the returned sheets. Run this script on')
    print('       data/overall_annotations.csv instead. The rater judgments are not released.')
    raise SystemExit(0)
ANN = os.environ.get('HUMAN_CSV', 'data/human_check_annotations.csv')
# non-ascii: functional
# The three answer options as they appear in the Korean sheet.
MAP = {'응답 1이 낫다': 1, '응답 2가 낫다': 2, '비슷하다': 0}
# One rater typed some answers instead of using the drop-down, writing the particle after
# '2' as '이' rather than '가'. The meaning is unambiguous, so the variant is read as option 2.
MAP['응답 2이 낫다'] = 2

def read(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb['3_전체선호']  # non-ascii: functional
    hdr = [str(c.value or '') for c in ws[1]]
    ci = next(i for i, h in enumerate(hdr) if h.startswith('번호'))  # non-ascii: functional
    ca = next(i for i, h in enumerate(hdr) if h.startswith('전체 선호'))  # non-ascii: functional
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        no, ans = row[ci], row[ca]
        if no in key:
            out[no] = MAP.get(str(ans).strip()) if ans is not None else None
    return out

def label(no, v):
    if v is None: return None
    if v == 0: return 'tie'
    return 'chosen' if v == key[no]['chosen_pos'] else 'rejected'

def majority(vals):
    c = collections.Counter(v for v in vals if v is not None)
    if not c: return None
    top, n = c.most_common(1)[0]
    return top if n >= 2 else 'split'

def fleiss(table, cats=('chosen', 'rejected', 'tie')):
    N = len(table); n = len(table[0])
    p = [sum(row.count(c) for row in table) / (N * n) for c in cats]
    P = [(sum(row.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for row in table]
    Pb, Pe = sum(P) / N, sum(x * x for x in p)
    return (Pb - Pe) / (1 - Pe) if Pe < 1 else float('nan')

if FROM_CSV:
    rows = list(csv.DictReader(open(sys.argv[1])))
    rids = sorted({r['rater'] for r in rows})
    key = {r['item_id']: dict(condition=r['condition'], subset=r['subset'], item_id=r['item_id']) for r in rows}
    nos = sorted(key)
    ans = {(r['rater'], r['item_id']): (r['overall'] or None) for r in rows}
    lab = {no: [ans.get((k, no)) for k in rids] for no in nos}
    raters = rids
else:
    key = {r['overall_no']: r for r in json.load(open(KEY))}
    raters = [read(p) for p in sys.argv[1:]]
    nos = sorted(key)
    lab = {no: [label(no, r.get(no)) for r in raters] for no in nos}
missing = sum(v is None for no in nos for v in lab[no])
print(f'raters {len(raters)}, pairs {len(nos)}, missing answers {missing}')
maj = {no: majority(lab[no]) for no in nos}

content = collections.defaultdict(list)
if os.path.exists(ANN):
    for r in csv.DictReader(open(ANN)):
        content[r['item_id']].append(r['content'])
cmaj = {iid: majority(v) for iid, v in content.items()}

for cond in ('B', 'C'):
    sub = [no for no in nos if key[no]['condition'] == cond]
    c = collections.Counter(maj[no] for no in sub)
    print(f'\n[1] overall majority, {cond} ({len(sub)} pairs): chosen {c["chosen"]}, rejected {c["rejected"]}, tie {c["tie"]}, split {c["split"]}')
    for k in range(len(raters)):
        ck = collections.Counter(lab[no][k] for no in sub)
        print(f'    rater {k+1}: chosen {ck["chosen"]}, rejected {ck["rejected"]}, tie {ck["tie"]}')

subB = [no for no in nos if key[no]['condition'] == 'B' and cmaj.get(key[no]['item_id']) == 'chosen']
c = collections.Counter(maj[no] for no in subB)
print(f'\n[2] B pairs whose content majority is chosen: {len(subB)}')
print(f'    overall majority chosen (English-carrying) {c["chosen"]}, other (target language) {c["rejected"]}, tie/split {c["tie"] + c["split"]}')
half = len(subB) / 2
verdict = ('error reading (overall follows content)' if c['chosen'] > half else
           'legitimate-preference reading (overall follows language)' if c['rejected'] > half else 'mixed')
print(f'    reading: {verdict}')

full = [lab[no] for no in nos if all(v is not None for v in lab[no])]
if full and len(raters) >= 2:
    print(f'\n[3] Fleiss kappa, overall preference: {fleiss(full):.3f} over {len(full)} pairs')
by_sub = collections.defaultdict(collections.Counter)
for no in nos:
    if key[no]['condition'] == 'B': by_sub[key[no]['subset']][maj[no]] += 1
print('    B by subset:', {s: dict(v) for s, v in by_sub.items()})

if FROM_CSV: raise SystemExit(0)
with open('overall_annotations.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rater', 'item_id', 'condition', 'subset', 'overall'])
    for k in range(len(raters)):
        for no in nos:
            w.writerow([k + 1, key[no]['item_id'], key[no]['condition'], key[no]['subset'], lab[no][k] or ''])
print('\nwrote overall_annotations.csv')
