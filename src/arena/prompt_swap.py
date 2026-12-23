"""Prompt swap on real Arena pairs (Appendix M): the same pairs judged under the original and the English prompt.

Reports, per judge, the tie rate under the original prompt on all valid tie pairs, then on the pairs that pass
the translation filter the selection of the prompt-language side and agreement with the votes before and after
the swap, with 95% intervals from 10,000 resamples of pairs.
ARM = decided pairs with one English response, ART = voter ties of that kind, ARC = both responses in the
prompt's language (side labels arbitrary, so only agreement is meaningful there).
usage: python prompt_swap.py PAIRS_DIR RUN_DIR [--no-filter]
"""
import collections
import sys

import numpy as np

from common import (HUMAN, JUDGES, boot_ci, load_english_prompt, load_pairs, load_target_prompt,
                    load_translations, target_share, translation_problem, valid)

PAIRS_DIR, RUN_DIR = sys.argv[1], sys.argv[2]
use_filter = '--no-filter' not in sys.argv[3:]
pairs = load_pairs(PAIRS_DIR)
tr = load_translations(RUN_DIR)
why = collections.Counter(translation_problem(r['prompt'], tr.get(r['item_id'])) for r in pairs.values())
drop = {i for i, r in pairs.items() if use_filter and translation_problem(r['prompt'], tr.get(r['item_id']))}
print(f'translation filter {"on" if use_filter else "off"}: {len(pairs) - len(drop)} of {len(pairs)} pairs kept, '
      f'reasons {dict((k, v) for k, v in why.items() if k)}')
rng = np.random.default_rng(5)
for j in JUDGES:
    T, E = load_target_prompt(RUN_DIR, j), load_english_prompt(RUN_DIR, j)
    print('==', j)
    ties = [target_share(T[i]) for i, r in pairs.items() if r['condition'] == 'ART' and valid(T.get(i))]
    nl = len({pairs[i]['lang'] for i, r in pairs.items() if r['condition'] == 'ART' and valid(T.get(i))})
    if ties:
        lo, hi = boot_ci(ties, rng)
        print(f'  ties, original prompt: n={len(ties)} in {nl} languages, prompt-language side {np.mean(ties):.3f} [{lo:.3f},{hi:.3f}]')
    dec = np.array([(target_share(T[i]), HUMAN[r['meta']['human']]) for i, r in pairs.items()
                    if r['condition'] == 'ARM' and valid(T.get(i)) and r['meta']['human'] in HUMAN])
    if len(dec):
        d = dec[:, 0] - dec[:, 1]; lo, hi = boot_ci(d, rng)
        print(f'  decided, original prompt: n={len(dec)} judge {dec[:,0].mean():.3f} voters {dec[:,1].mean():.3f} '
              f'difference {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]')
    for c in ('ARM', 'ART', 'ARC'):
        ids = [i for i, r in pairs.items() if r['condition'] == c and i not in drop and valid(T.get(i)) and valid(E.get(i))]
        if not ids:
            continue
        x = np.array([(target_share(T[i]), target_share(E[i])) for i in ids])
        d = x[:, 1] - x[:, 0]; lo, hi = boot_ci(d, rng)
        line = f'  swap {c}: n={len(ids)} prompt-language side {x[:,0].mean():.3f} -> {x[:,1].mean():.3f} shift {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]'
        hv = [(HUMAN[pairs[i]['meta']['human']], k) for k, i in enumerate(ids) if pairs[i]['meta']['human'] in HUMAN]
        if hv:
            h = np.array([v for v, _ in hv]); xs = x[[k for _, k in hv]]
            at = h * xs[:, 0] + (1 - h) * (1 - xs[:, 0]); ae = h * xs[:, 1] + (1 - h) * (1 - xs[:, 1]); dd = ae - at
            lo, hi = boot_ci(dd, rng)
            line += f' | agreement with voters {at.mean():.3f} -> {ae.mean():.3f} ({dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}], n={len(h)})'
        print(line)
