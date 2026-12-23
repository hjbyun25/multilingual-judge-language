"""Alignment of an original target-language response with its substituted version.
Returns the replaced spans, which the human-check sheets highlight for the meaning task."""
import re, difflib

# non-ascii: functional
# The Hangul syllable range, used to count Korean characters. It is pattern content.
HANGUL=re.compile(r'[가-힣]')
def norm(s): return re.sub(r'\s+',' ',s).strip()
def align(orig, sub, min_equal=25):
    """Character diff of the original target-language text against its substituted version.
    Equal runs are kept sentences; the rest are substituted spans. Equal runs shorter than
    min_equal characters (shared numbers, quoted English words, punctuation) are absorbed
    into the surrounding span. Returns spans [(original, replacement)], ok flag."""
    a, b = norm(orig), norm(sub)
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    spans = []; cur = None
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'equal' and (i2 - i1) >= min_equal:
            if cur: spans.append(cur); cur = None
            continue
        if cur is None: cur = [i1, i2, j1, j2]
        else: cur[1], cur[3] = i2, j2
    if cur: spans.append(cur)
    out = [(a[i1:i2].strip(), b[j1:j2].strip()) for i1, i2, j1, j2 in spans]
    out = [(o, e) for o, e in out if o or e]
    ok = bool(out) and all(o and e and HANGUL.search(o) and len(HANGUL.findall(e)) < 0.2*max(1,len(e)) for o, e in out)
    return out, ok
