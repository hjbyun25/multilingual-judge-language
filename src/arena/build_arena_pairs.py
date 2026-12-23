"""Build judge pairs from public Chatbot Arena votes (Appendix M).

Mismatch set M: single-turn conversations with a non-English prompt, one response in the prompt's
language and the other in English. Control set C: both responses in the prompt's language, sampled
to the size of M. Ties are kept for reporting but excluded from human rates.
Rules: prompt >= 15 and responses >= 20 non-space characters; language confidence >= 0.8 for the
prompt and each response; prompts that mention English or translation are dropped; pairs longer
than 12,000 characters in total are dropped.
usage: python build_arena_pairs.py DATA_DIR OUT_JSONL
"""
import sys, os, json, glob, random, re
import pandas as pd
from lingua import LanguageDetectorBuilder
DATA, OUT = sys.argv[1], sys.argv[2]
det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

def lang(text):
    t = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks carry no language
    t = re.sub(r"\s+", " ", t).strip()[:2000]
    if len(t.replace(" ", "")) < 15: return None, 0.0
    vals = det.compute_language_confidence_values(t)
    if not vals: return None, 0.0
    return vals[0].language.iso_code_639_1.name.lower(), vals[0].value

def first_turns(conv):
    if isinstance(conv, str): conv = json.loads(conv)
    conv = [dict(m) for m in conv]
    u = [m for m in conv if m.get('role') == 'user']; a = [m for m in conv if m.get('role') == 'assistant']
    return (u[0]['content'] if u else None), (a[0]['content'] if a else None), len(u)

def load():
    recs = []
    for f in glob.glob(os.path.join(DATA, '**', '*.parquet'), recursive=True) + glob.glob(os.path.join(DATA, '**', '*.jsonl'), recursive=True) + glob.glob(os.path.join(DATA, '**', '*.csv'), recursive=True):
        df = pd.read_parquet(f) if f.endswith('.parquet') else (pd.read_json(f, lines=True) if f.endswith('.jsonl') else pd.read_csv(f))
        src = os.path.relpath(f, DATA).split(os.sep)[0]
        for i, r in df.iterrows():
            r = r.to_dict()
            if 'conversation_a' in r:
                p, ra, na = first_turns(r['conversation_a']); _, rb, nb = first_turns(r['conversation_b'])
                w = str(r.get('winner', ''))
                win = 'a' if w == 'model_a' else 'b' if w == 'model_b' else 'tie'
                turns = max(na, nb)
            elif 'response_a' in r:     # 55k format, JSON-encoded lists of turns
                P, A, Bv = (json.loads(r[k]) if isinstance(r[k], str) and r[k].startswith('[') else [r[k]] for k in ('prompt', 'response_a', 'response_b'))
                p, ra, rb, turns = P[0], A[0], Bv[0], len(P)
                win = 'a' if r.get('winner_model_a') == 1 else 'b' if r.get('winner_model_b') == 1 else 'tie'
            else:
                continue
            if not (isinstance(p, str) and isinstance(ra, str) and isinstance(rb, str)): continue
            recs.append(dict(src=src, qid=str(r.get('question_id', r.get('id', i))), model_a=r.get('model_a'), model_b=r.get('model_b'),
                             prompt=p, ra=ra, rb=rb, win=win, turns=turns, dlang=r.get('language')))
    return recs

recs = load(); print('records', len(recs), {s: sum(r['src'] == s for r in recs) for s in {r['src'] for r in recs}})
src = sorted({r['src'] for r in recs})[0] if len({r['src'] for r in recs}) > 1 else None
pref = ['lmsys__chatbot_arena_conversations', 'lmarena-ai__arena-human-preference-100k', 'lmarena-ai__arena-human-preference-55k']
src = next((s for s in pref if any(r['src'] == s for r in recs)), None)
recs = [r for r in recs if r['src'] == src]; print('using', src, len(recs))
KW = re.compile("english|translat|\uc601\uc5b4|\ubc88\uc5ed|\u82f1\u8bed|\u82f1\u6587|\u82f1\u8a9e|\u7ffb\u8a33|\u7ffb\u8bd1|anglais|tradu|ingl\u00e9s|ingles|englisch|\u00fcbersetz|inglese|\u0430\u043d\u0433\u043b\u0438\u0439\u0441\u043a|\u043f\u0435\u0440\u0435\u0432", re.I)   # English or translation, in the main prompt languages
M, C, stats = [], [], dict(multi=0, short=0, kw=0, long=0, lowconf=0, eng_prompt=0)
for r in recs:
    if r['turns'] != 1: stats['multi'] += 1; continue
    if r.get('dlang') == 'English': stats['eng_prompt'] += 1; continue   # dataset label; lingua must also agree below
    if len(r['prompt'].replace(' ', '')) < 15 or min(len(r['ra'].replace(' ', '')), len(r['rb'].replace(' ', ''))) < 20: stats['short'] += 1; continue
    if len(r['prompt']) + len(r['ra']) + len(r['rb']) > 12000: stats['long'] += 1; continue
    lp, cp = lang(r['prompt'])
    if lp is None or cp < 0.8: stats['lowconf'] += 1; continue
    if lp == 'en': stats['eng_prompt'] += 1; continue
    if KW.search(r['prompt']): stats['kw'] += 1; continue
    la, ca = lang(r['ra']); lb, cb = lang(r['rb'])
    if la is None or lb is None or ca < 0.8 or cb < 0.8: stats['lowconf'] += 1; continue
    base = dict(qid=r['qid'], lang=lp, model_a=r['model_a'], model_b=r['model_b'], win=r['win'])
    if {la, lb} == {lp, 'en'}:
        tgt_is_a = la == lp
        M.append({**base, 'prompt': r['prompt'], 'side_target': r['ra'] if tgt_is_a else r['rb'], 'side_english': r['rb'] if tgt_is_a else r['ra'],
                  'human': 'tie' if r['win'] == 'tie' else ('target' if (r['win'] == 'a') == tgt_is_a else 'english')})
    elif la == lp and lb == lp:
        C.append({**base, 'prompt': r['prompt'], 'side_target': r['ra'], 'side_english': r['rb'],
                  'human': 'tie' if r['win'] == 'tie' else ('target' if r['win'] == 'a' else 'english')})
random.Random(20261009).shuffle(C); C = C[:len(M)]   # the judged subset of 600 untied pairs per set is drawn by sample_pairs.py
print('excluded', stats); print('M', len(M), 'C', len(C))
from collections import Counter
print('M languages', Counter(x['lang'] for x in M).most_common(12)); print('M human', Counter(x['human'] for x in M)); print('C human', Counter(x['human'] for x in C))
with open(OUT, 'w') as f:
    for k, rows in (('ARM', M), ('ARC', C)):
        for x in rows:
            f.write(json.dumps({'id': f"{x['lang']}_{x['qid']}_{k}", 'item_id': x['qid'], 'lang': x['lang'], 'subset': 'arena', 'condition': k,
                                'prompt': x['prompt'], 'side_target': x['side_target'], 'side_english': x['side_english'],
                                'meta': {'human': x['human'], 'model_a': x['model_a'], 'model_b': x['model_b']}}, ensure_ascii=False) + '\n')
chars = sum(len(x['prompt']) + len(x['side_target']) + len(x['side_english']) for x in M + C)
print('total chars', chars, 'approx input tokens per judge (2 orders, chars/2.5):', round(chars * 2 / 2.5 / 1e6, 2), 'M')

# Pairs of the mismatch set that voters called a tie, judged separately (condition ART).
with open(OUT.replace('.jsonl', '_ties.jsonl'), 'w') as f:
    for x in M:
        if x['human'] == 'tie':
            f.write(json.dumps({'id': f"{x['lang']}_{x['qid']}_ART", 'item_id': x['qid'], 'lang': x['lang'], 'subset': 'arena', 'condition': 'ART',
                                'prompt': x['prompt'], 'side_target': x['side_target'], 'side_english': x['side_english'],
                                'meta': {'human': 'tie', 'model_a': x['model_a'], 'model_b': x['model_b']}}, ensure_ascii=False) + '\n')
