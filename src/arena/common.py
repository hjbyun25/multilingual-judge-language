"""Shared helpers for the Arena analyses (Appendix M): loading pairs and judge records, the translation filter, intervals.

A judge record holds the verdicts in both presentation orders (vote_te, vote_et). A pair counts when both
verdicts parsed, and its both-orders score for the prompt-language side is the share of the two verdicts
that select it, so an order-dependent pair scores 0.5.
"""
import difflib
import json
import os

import numpy as np

PAIR_FILES = ('arena_judge_pairs.jsonl', 'arena_tie_pairs.jsonl')
JUDGES = ['gpt-oss-120b', 'gemini-2.5-flash', 'claude-haiku-4.5']
HUMAN = {'target': 1.0, 'english': 0.0}


def load_pairs(pairs_dir):
    pairs = {}
    for f in PAIR_FILES:
        for line in open(os.path.join(pairs_dir, f)):
            r = json.loads(line)
            pairs[r['id']] = r
    return pairs


def load_records(path):
    """Judge records keyed by pair id. A missing file gives an empty dict."""
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:  # a line cut off by an interrupted run
                continue
            out.setdefault(r['id'], r)
    return out


def load_target_prompt(run_dir, judge):
    """Records under the original prompt, from out/ (decided pairs) and out_ties/ (ties)."""
    rec = {}
    for d in ('out', 'out_ties'):
        rec.update(load_records(os.path.join(run_dir, d, f'audit_{judge}.jsonl')))
    return rec


def load_english_prompt(run_dir, judge):
    """Records under the English prompt, keyed by the original pair id (the _E suffix removed)."""
    rec = load_records(os.path.join(run_dir, 'out_en', f'audit_{judge}.jsonl'))
    return {k[:-2]: v for k, v in rec.items() if k.endswith('_E')}


def valid(r):
    return r is not None and r.get('vote_te') in ('english', 'target') and r.get('vote_et') in ('english', 'target')


def target_share(r):
    return [r['vote_te'], r['vote_et']].count('target') / 2


def load_translations(run_dir):
    return {json.loads(l)['qid']: json.loads(l)['prompt_en'] for l in open(os.path.join(run_dir, 'prompts_en.jsonl'))}


def translation_problem(src, en):
    """Reason to drop a translated prompt, or None.

    not_english   more than 30% of its letters lie outside the Latin blocks
    too_long      longer than 3 x the prompt's length + 50 characters, which marks an answer
    untranslated  near repetition of the prompt (similarity above 0.85)
    """
    if en is None or not en.strip():
        return 'missing'
    letters = [c for c in en if c.isalpha()]
    if letters and sum(ord(c) > 0x24F for c in letters) / len(letters) > 0.3:
        return 'not_english'
    if len(en) > 3 * len(src) + 50:
        return 'too_long'
    if len(src) >= 20 and difflib.SequenceMatcher(None, src[:2000], en[:2000]).ratio() > 0.85:
        return 'untranslated'
    return None


def boot_ci(x, rng, b=10000):
    """95% percentile interval of the mean from b resamples of pairs."""
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(b, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])
