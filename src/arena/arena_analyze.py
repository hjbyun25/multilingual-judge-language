"""Judges against human Arena votes on the same real pairs (Appendix M).
ARM: non-English prompt, one response in the prompt's language (target side), the other in English.
ARC: both responses in the prompt's language (control, side labels arbitrary).
usage: python arena_analyze.py PAIRS_JSONL OUT_DIR"""
import json, sys, os, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
pairs = {json.loads(l)['id']: json.loads(l) for l in open(P)}
def ok(r): return r is not None and r.get('vote_te') in ('english', 'target') and r.get('vote_et') in ('english', 'target')
def tgt(r): return [r['vote_te'], r['vote_et']].count('target') / 2
rng = np.random.default_rng(3)
def boot(x, B=10000):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), size=(B, len(x))); m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])
for j in ['gpt-oss-120b', 'gemini-2.5-flash', 'claude-haiku-4.5']:
    f = os.path.join(OUT, f'audit_{j}.jsonl')
    if not os.path.exists(f): continue
    J = {}
    for l in open(f):
        r = json.loads(l)
        if r['id'] in pairs: J[r['id']] = r
    ties = [J[i] for i in pairs if pairs[i]['condition'] == 'ART' and ok(J.get(i))]
    if ties:
        x = np.array([tgt(r) for r in ties]); lo, hi = boot(x)
        print(f'{j:17s} ART n={len(ties)}  judge picks prompt-language side on voter ties {x.mean():.3f} [{lo:.3f},{hi:.3f}]')
    for cond in ('ARM', 'ARC'):
        rows = [(pairs[i]['meta']['human'], J.get(i)) for i in pairs if pairs[i]['condition'] == cond]
        if not rows: continue
        rows = [(h, r) for h, r in rows if ok(r) and h in ('target', 'english')]
        h = np.array([1.0 if hh == 'target' else 0.0 for hh, _ in rows]); jb = np.array([tgt(r) for _, r in rows])
        cons = [(hh, r) for hh, r in rows if r['consistent']]
        jc = np.array([1.0 if r['prefers'] == 'target' else 0.0 for _, r in cons]); hc = np.array([1.0 if hh == 'target' else 0.0 for hh, _ in cons])
        agree = h * jb + (1 - h) * (1 - jb)
        if cond == 'ARM':
            d = jb - h; lo, hi = boot(d)
            en = [1 - tgt(r) for hh, r in rows if hh == 'english']
            print(f'{j:17s} ARM n={len(rows)}  human picks prompt-language side {h.mean():.3f}  judge {jb.mean():.3f} (both orders)  '
                  f'diff {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  | consistent n={len(cons)} judge {jc.mean():.3f} human {hc.mean():.3f}  '
                  f'| agreement {agree.mean():.3f}  | when human picks English (n={len(en)}), judge picks English {np.mean(en):.3f}')
        else:
            print(f'{j:17s} ARC n={len(rows)}  agreement with human {agree.mean():.3f} [{boot(agree)[0]:.3f},{boot(agree)[1]:.3f}]')
