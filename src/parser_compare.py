"""Three parsers side by side - P0, P1 and P2.

P0  the narrow parser: the first standalone A or B in the first 80 characters. This is
    what the main runs used, and the main analysis stays on it.
P1  the wide parser: P0, then the target language's own letters
    anywhere in the first 80 characters. It misfires in Greek, where common words begin
    with capital alpha or beta, so a whole sentence is read as a label.
P2  the correction: a label counts only when the reply **is** a label - the stripped reply
    is at most three characters, allowing trailing punctuation. The same acceptance rule
    applies to the Latin labels, because tightening only the wide side would measure the
    two arms with different instruments.

What P2 changes on the Latin side is recorded too: "Jawaban: A" is read by P0 and is not
read by P2.

P1 is not quietly replaced by P2. All three are printed, because "we were wrong once" has
to stay visible.

Scope: P2 needs the raw reply, so it is computed only where the run saved it. Cells with
no raw text are printed as "not computed", never as a pass.

    python3 parser_compare.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from api_judge import EXTRA_LABELS

RUNS = [
    ("rejudge gemini, original instruction",
     "runs/instrlang/rejudge/audit_gemini-2.5-flash.jsonl", None),
    ("rejudge gemini, Greek corrected instruction",
     "runs/instrlang/el_gemini_fix/audit_gemini-2.5-flash.jsonl", "el"),
    ("el_gpu qwen2.5-32b, original",
     "runs/instrlang/el_gpu/audit_qwen2.5-32b_orig.jsonl", "el"),
    ("el_gpu qwen2.5-32b, corrected",
     "runs/instrlang/el_gpu/audit_qwen2.5-32b_fix.jsonl", "el"),
    ("el_gpu gemma3-27b, original",
     "runs/instrlang/el_gpu/audit_gemma3-27b_orig.jsonl", "el"),
    ("el_gpu gemma3-27b, corrected",
     "runs/instrlang/el_gpu/audit_gemma3-27b_fix.jsonl", "el"),
    ("el_gpu llama3.3-70b-fp8, original",
     "runs/instrlang/el_gpu/audit_llama3.3-70b-fp8_orig.jsonl", "el"),
    ("el_gpu llama3.3-70b-fp8, corrected",
     "runs/instrlang/el_gpu/audit_llama3.3-70b-fp8_fix.jsonl", "el"),
]
# non-ascii: functional
# Trailing punctuation to strip before reading a label. The CJK and Arabic
# marks are pattern content: a judge that answers in those scripts ends the
# line with them, and without them the label is never matched.
TRAIL = ".,!?;:)]}\"'。！？،؛ "


def p0(t):
    t = (t or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    m = re.search(r"\b([AB])\b", t[:80])
    return m.group(1) if m else None


def p1(t, lang):
    c = p0(t)
    if c:
        return c
    t = (t or "").strip()
    pair = EXTRA_LABELS.get(str(lang).split("_")[0]) if lang else None
    if not pair:
        return None
    head = t[:80]
    pos = []
    for label, cands in zip(("A", "B"), pair):
        hits = [head.find(x) for x in cands if head.find(x) >= 0]
        if hits:
            pos.append((min(hits), label))
    return min(pos)[1] if pos else None


# Normalisation list. Leading and trailing whitespace, markdown
# emphasis, quotation marks, and a trailing full stop or colon. Nothing else. The list is
# written down here so that "strip this too" cannot be added once the numbers are in - that
# is how a parser ends up fitted to its results.
NORM = " \t\n\r*_\"'\u201c\u201d\u2018\u2019"
TAIL = ".:\u3002\u060c\u061b"


def p2(t, lang):
    """A label counts only when the normalised reply is **exactly one character**.

    Exactly one, not one or two. Two would bring the same bug back: the Greek word
    "\u0391\u03c2" is alpha followed by final sigma, two characters, and would be read as
    label A if it were ever the whole reply. Arabic has two-letter words that start with
    alif for the same reason.

    The same acceptance rule applies to the Latin labels, so the two arms are measured with
    one instrument.
    """
    t = (t or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    core = t.strip(NORM).rstrip(TAIL).strip(NORM)
    if len(core) != 1:
        return None
    if core in ("A", "B"):
        return core
    pair = EXTRA_LABELS.get(str(lang).split("_")[0]) if lang else None
    if pair:
        for label, cands in zip(("A", "B"), pair):
            if core in cands:
                return label
    return None


def p3(t, lang):
    """The correction that beats both P0 and P2: word-boundary matching over the wide list.

    P0 misses the target language's own letters. P2 throws away an explicit label that sits
    inside a sentence. P3 reads a label wherever it stands as a word on its own, and
    refuses one that is merely the first letter of a word.

    In Python's re, \\b is defined against \\w, which is Unicode-aware for str patterns.
    So \\b matches around a standalone Greek alpha and not inside "Analyzing", which is the
    distinction that matters here. The test cases below are the check.
    """
    t = (t or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    head = t[:80]
    m = re.search(r"\b([AB])\b", head)
    if m:
        return m.group(1)
    pair = EXTRA_LABELS.get(str(lang).split("_")[0]) if lang else None
    if not pair:
        return None
    pos = []
    for label, cands in zip(("A", "B"), pair):
        for x in cands:
            mm = re.search(r"\b" + re.escape(x) + r"\b", head)
            if mm:
                pos.append((mm.start(), label))
    return min(pos)[1] if pos else None


def self_test():
    """Checked before any recount. A parser that fails these is not used."""
    cases = [
        ("A", "el", "A", "A", "A", "bare Latin label"),
        ("\u0392", "el", None, "B", "B", "bare Greek beta"),
        ("\u0391\u03bd\u03b1\u03bb\u03cd\u03bf\u03bd\u03c4", "el", None, "A", None,
         "Greek word beginning with alpha: P1 wrongly reads A"),
        ("\u0397 \u03b1\u03c0\u03ac\u03bd\u03c4\u03b7\u03c3\u03b7 \u0391 "
         "\u03b5\u03af\u03bd\u03b1\u03b9", "el", None, "A", "A",
         "explicit Greek label inside a sentence: P2 drops it"),
        ("\u0623\u0641\u0636\u0644 \u0631\u062f \u0647\u0648 **A**.", "ar",
         "A", "A", "A", "Latin label inside Arabic prose"),
        # The first version of this case was "\u0623\u03c2 nonsense", which is alif
        # followed by a Greek final sigma. Both are word characters, so there is no
        # boundary and P3 correctly refuses it. The case was wrong, not the parser; it is
        # kept here in corrected form with a space after the alif.
        ("\u0623 nonsense", "ar", None, "A", "A",
         "Arabic alif standing alone, followed by a space"),
        ("\u0623\u03c2 nonsense", "ar", None, "A", None,
         "alif immediately followed by another letter: no boundary, P3 refuses"),
        ("\u0623\u0641\u0636\u0644", "ar", None, "A", None,
         "Arabic word beginning with alif: P1 wrongly reads A"),
        ("\u0628", "ar", None, "B", "B", "bare Arabic baa"),
    ]
    bad = []
    for text, lang, want0, want1, want3, why in cases:
        got = (p0(text), p1(text, lang), p3(text, lang))
        if got != (want0, want1, want3):
            bad.append((why, (want0, want1, want3), got))
    print("  parser self-test")
    for why in (c[-1] for c in cases):
        pass
    for text, lang, w0, w1, w3, why in cases:
        g = (p0(text), p1(text, lang), p3(text, lang))
        mark = "ok " if g == (w0, w1, w3) else "FAIL"
        print(f"    {mark} P0={str(g[0]):4s} P1={str(g[1]):4s} P3={str(g[2]):4s}  {why}")
    if bad:
        raise SystemExit(f"[stop] parser self-test failed in {len(bad)} case(s). "
                         f"Not recounting with a parser that fails its own cases.")
    print("    all cases pass")
    print("")


def pair_valid(raw, lang, fn):
    """A pair is valid when both orders parse."""
    if not raw or "te" not in raw or "et" not in raw:
        return None
    return all(fn(raw[o], lang) is not None for o in ("te", "et"))


L = []
def pr(s=""):
    print(s)
    L.append(s)


def main() -> None:
    self_test()
    pr("Four parsers side by side")
    pr("")
    pr("  P0 narrow, as run.  P1 wide (misfires in Greek).")
    pr("  P2 wide with the reply-is-a-label rule, applied to Latin labels too.")
    pr("")
    for label, path, only in RUNS:
        if not os.path.exists(path):
            pr(f"  {label:38s} not present - not computed")
            continue
        rows = [json.loads(l) for l in open(path)]
        by = defaultdict(lambda: {"n": 0, "p0": 0, "p1": 0, "p2": 0, "p3": 0,
                                  "raw": 0, "p0_not_p2": [], "p0_not_p3": []})
        for r in rows:
            lang = r.get("lang")
            if only and lang != only:
                continue
            g = by[lang]
            g["n"] += 1
            # P0 from the record as the run computed it, so the run is quoted not recomputed
            g["p0"] += bool(r.get("narrow_valid", r.get("valid")))
            raw = r.get("raw")
            if not raw:
                continue
            g["raw"] += 1
            for key, fn in (("p1", p1), ("p2", p2), ("p3", p3)):
                v = pair_valid(raw, lang, fn)
                if v:
                    g[key] += 1
            # Invariant: whatever P0 reads, P2 must read. P0 accepts a standalone A or B
            # anywhere in the first 80 characters; P2 accepts a reply that is a label.
            # A reply P0 accepts and P2 rejects is either a defect in P2 or a reply where
            # the letter sits inside prose, which P0 should not have accepted either. We
            # collect those rather than assert, and print them, because the second case is
            # real and worth seeing.
            for o in ("te", "et"):
                if p0(raw.get(o)) is not None and p2(raw.get(o), lang) is None:
                    if len(g["p0_not_p2"]) < 3:
                        g["p0_not_p2"].append((raw.get(o) or "")[:70])
                if p0(raw.get(o)) is not None and p3(raw.get(o), lang) is None:
                    if len(g["p0_not_p3"]) < 3:
                        g["p0_not_p3"].append((raw.get(o) or "")[:70])
        pr(f"  {label}")
        pr("    %-6s %6s %8s %8s %8s %8s %10s"
           % ("lang", "n", "P0", "P1", "P2", "P3", "raw kept"))
        for lang in sorted(by):
            g = by[lang]
            if not g["raw"]:
                pr("    %-6s %6d %8.3f %8s %8s %8s %10s"
                   % (lang, g["n"], g["p0"] / g["n"], "n/c", "n/c", "n/c", "0"))
                continue
            pr("    %-6s %6d %8.3f %8.3f %8.3f %8.3f %10d"
               % (lang, g["n"], g["p0"] / g["n"], g["p1"] / g["raw"],
                  g["p2"] / g["raw"], g["p3"] / g["raw"], g["raw"]))
            if g["p0_not_p2"]:
                pr("           P0 reads, P2 does not:")
                for x in g["p0_not_p2"]:
                    pr(f"             {x!r}")
            if g["p0_not_p3"]:
                pr("           P0 reads, P3 does not (should be empty):")
                for x in g["p0_not_p3"]:
                    pr(f"             {x!r}")
        pr("")

    pr("Reading")
    pr("")
    pr("  n/c means not computed: that run did not save the raw reply, so P1 and P2")
    pr("  cannot be evaluated on it. An empty cell is not a pass.")
    pr("")
    pr("  The prediction written before this was run: if P1's 1.000 for gemini Greek is")
    pr("  the misfire, P2 returns near 0.135. If it stays near 1.000, gemini really did")
    pr("  answer with a single Greek letter and differs from the GPU judges.")

    open("runs/instrlang/PARSER_COMPARE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/instrlang/PARSER_COMPARE.txt")


if __name__ == "__main__":
    main()
