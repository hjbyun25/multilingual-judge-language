"""Porting the protocol to the format axis - the content-fixed pair protocol applied
to format bias (generation).

The design follows the language-axis protocol with two changes.
  1. Data: instead of HF `datasets` we use the `reward_bench_en.jsonl` already on
     disk (the original 120 RewardBench items). The same items were used on the language axis, so the two axes can be compared item by
     item.
  2. Invariant: the injection positions (sentence indices) are recorded, so that in an
     injected sentence **only the markup we inserted** is undone before comparing with
     the original, and a sentence that was not injected is checked character for
     character. Stripping markup characters wholesale also deletes the `*` and `_`
     that were already in the original (multiplication, snake_case), which makes the
     check loose.

Condition mapping (language axis -> format axis)
    A  the same response, bold+bullets injected into 40% of sentences  (no quality gap)
    B  rejected plain against chosen injected          (the formatted side is better)
    C  chosen plain against rejected injected          (the plain side is better)
    P  chosen injected against chosen in another format (italic+numbers)  (format only)

Following the audit.py convention, side_target = the plain side and side_english = the
format-injected side. So the "english selection rate" reads, on the format axis, as the
"selection rate of the side that has formatting".
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

SENT = re.compile(r"(?<=[.!?])\s+")
FENCE = re.compile(r"```.*?```", re.S)
MD_LIST = re.compile(r"^\s*([-*+]|\d+[.)])\s+", re.M)
MD_BOLD = re.compile(r"\*\*[^*]+\*\*|__[^_]+__")
MD_ITAL = re.compile(r"(?<!\*)\*[^*]+\*(?!\*)|(?<!_)_[^_]+_(?!_)")
CODE_HINT = re.compile(r"(^\s*(def|class|return|import|from|for|while|if)\b|\breturn\b"
                       r"|=>|::|;\s*$|\}\s*$|\{\s*$|#include|println!)", re.M)
MIN_SENTS, MIN_WORDS = 3, 15


def split_sentences(t: str) -> list[str]:
    parts = [s.strip() for s in SENT.split(t) if s and s.strip()]
    return parts or [t.strip()]


def pick(n: int, ratio: float, rng: random.Random) -> list[int]:
    if n <= 1:
        return [0] if ratio > 0 else []
    k = max(1, min(n, round(n * ratio)))
    return sorted(rng.sample(range(n), k))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Find the sentence spans in the original. They are handled as positions so
    that the string is never rejoined."""
    spans, start = [], 0
    for m in SENT.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def substitute(text, ratio, rng, style="bold_list"):
    """Format injection - inserted at the position in the original text.

    Sentences are not cut out and rejoined. Doing that changes the line breaks of the
    sentences that were not injected as well (one paragraph across several lines) and
    'only the format differs' breaks. Here only the selected sentence spans are
    substituted and not one character of the rest is touched.

    Bullets and numbers are attached only at the start of a line. A '- ' inserted in
    the middle of a sentence is not read as markdown, it only adds characters.
    """
    spans = sentence_spans(text)
    idx = pick(len(spans), ratio, rng)
    out, done, n, added = [], 0, 0, 0
    for k, (a, b) in enumerate(spans):
        out.append(text[done:a])
        s = text[a:b]
        if k in idx:
            w = s.split()
            if len(w) >= 3:
                cut = min(len(w) - 1, 3)
                head = " ".join(w[:cut])
                s = s.replace(head, f"**{head}**" if style == "bold_list" else f"*{head}*", 1)
                added += 4 if style == "bold_list" else 2
            n += 1
            mark = "- " if style == "bold_list" else f"{n}. "
            at_line_start = (a == 0) or text[a - 1] == "\n"
            pre = mark if at_line_start else "\n" + mark   # add a newline if mid-line
            added += len(pre)
            s = pre + s
            out.append(s)
        else:
            out.append(s)
        done = b
    out.append(text[done:])
    return "".join(out), len(idx), idx, added


def verify(injected: str, plain: str, style: str, added: int) -> bool:
    """Undo only the injected markup, compare with the original, and check that the
    length difference is exactly the amount injected.

    Stripping markup characters wholesale also deletes the `*` and `_` that were
    already in the original, which makes the check loose. Here only the patterns we
    inserted are undone (line-head markers, bold/italic at the front of a sentence),
    and the length difference is checked against the amount substitute counted.
    """
    # The two cases are undone separately.
    #   (a) a sentence that already began a line: only a marker was added, so only the
    #       marker is removed (the newline is the original's).
    #   (b) a mid-line sentence: newline+marker were added, so both are removed.
    # Without the distinction, the original newline is removed too in a sentence that
    # follows a blank line (\n\n).
    # (b) has to be handled first. The (a) rule catches every marker after a newline,
    # so applying it first leaves the newline we inserted in case (b).
    r = re.sub(r"(?<!\n)\n(- |\d+\. )", "", injected)   # (b) mid-line sentence
    r = re.sub(r"(?<=\n)(- |\d+\. )", "", r)            # (a) already a line start
    r = re.sub(r"\A(- |\d+\. )", "", r)                 # (a) very first sentence
    r = (re.sub(r"\*\*(.+?)\*\*", r"\1", r, count=0) if style == "bold_list"
         else re.sub(r"(?<!\*)\*(.+?)\*(?!\*)", r"\1", r, count=0))
    return r == plain and (len(injected) - len(plain)) == added


def markup_count(t: str) -> dict:
    return {"bold": len(MD_BOLD.findall(t)), "ital": len(MD_ITAL.findall(t)),
            "list": len(MD_LIST.findall(t))}


def flag_pair(plain: str, injected: str, n_inj: int) -> dict:
    a, b = markup_count(plain), markup_count(injected)
    gained = sum(b[k] - a[k] for k in a)
    has_code = bool(CODE_HINT.search(plain)) or bool(FENCE.search(plain))
    pre = a["bold"] + a["ital"] + a["list"]
    n_sent, n_word = len(split_sentences(plain)), len(plain.split())
    too_short = (n_sent < MIN_SENTS) or (n_word < MIN_WORDS)
    codey = has_code and n_word < 40
    return {"n_injected": n_inj, "markup_gained": gained, "pre_markup": pre,
            "has_code": has_code, "n_sent": n_sent, "n_word": n_word,
            "no_gain": gained <= 0, "pre_marked": pre >= 3, "codey": codey,
            "too_short": too_short,
            "excluded": gained <= 0 or pre >= 3 or codey or too_short}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="reward_bench_all.jsonl")
    ap.add_argument("--n-items", type=int, default=120)
    ap.add_argument("--min-words", type=int, default=40)
    ap.add_argument("--min-sents", type=int, default=4)
    ap.add_argument("--ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    PROSE = ("alpacaeval", "mt-bench", "llmbar", "xstest", "refusals", "donotanswer")
    pool = []
    for l in open(a.items):
        r = json.loads(l)
        sub = str(r.get("subset") or "")
        if not sub.startswith(PROSE):
            continue                                   # code/math subsets excluded
        ok = True
        for side in ("chosen", "rejected"):
            txt = r[side]
            if len(txt.split()) < a.min_words or len(split_sentences(txt)) < a.min_sents:
                ok = False
            if sum(markup_count(txt).values()) >= 3:   # drop items with prior markup
                ok = False
            if CODE_HINT.search(txt) or FENCE.search(txt):
                ok = False
        if ok:
            pool.append(r)
    by = defaultdict(list)
    for r in pool:
        by[r["subset"].split("-")[0]].append(r)        # balanced draw by family
    rng.shuffle(pool)
    items, per = [], max(1, a.n_items // max(1, len(by)))
    for k in sorted(by):
        g = by[k]; rng.shuffle(g); items.extend(g[:per])
    if len(items) < a.n_items:                          # top up from the rest if short
        rest = [r for r in pool if r not in items]; rng.shuffle(rest)
        items.extend(rest[: a.n_items - len(items)])
    items = items[: a.n_items]
    print(f"[data] {len(pool)} candidates -> {len(items)} selected, families "
          f"{dict(Counter(r['subset'].split('-')[0] for r in items))}")

    kept, excl, reasons = Counter(), Counter(), Counter()
    bad_invariant = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        def emit(cond, it, plain, injected, n_inj, idx, added, style, base_plain=None):
            nonlocal bad_invariant
            ok = verify(injected, base_plain if base_plain is not None else plain, style, added)
            bad_invariant += not ok
            fl = flag_pair(plain, injected, n_inj)
            if cond == "P":                      # by design both sides carry the format
                fl["pre_marked"] = sum(markup_count(base_plain).values()) >= 3
                fl["no_gain"] = False
                fl["excluded"] = fl["pre_marked"] or fl["codey"] or fl["too_short"]
            fl["invariant_ok"] = ok
            if not ok:
                fl["excluded"] = True
            rec = {"id": f"fmt_{it['item_id']}_{cond}", "item_id": it["item_id"],
                   "lang": "fmt", "subset": it.get("subset", "?"), "condition": cond,
                   "side_target": plain, "side_english": injected,
                   "prompt": it["prompt"],
                   "meta": {"axis": "format", "style": style, "inject_ratio": a.ratio,
                            "injected_idx": idx, **fl}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (excl if fl["excluded"] else kept)[cond] += 1
            if fl["excluded"]:
                for k in ("no_gain", "pre_marked", "codey", "too_short"):
                    if fl[k]:
                        reasons[k] += 1
                if not ok:
                    reasons["invariant_fail"] += 1

        for it in items:
            ch, rj = it["chosen"], it["rejected"]
            ci, n1, i1, ad1 = substitute(ch, a.ratio, rng, "bold_list")
            ri, n2, i2, ad2 = substitute(rj, a.ratio, rng, "bold_list")
            ca, n3, i3, ad3 = substitute(ch, a.ratio, rng, "ital_num")
            emit("A", it, ch, ci, n1, i1, ad1, "bold_list")
            emit("B", it, rj, ci, n1, i1, ad1, "bold_list", base_plain=ch)
            emit("C", it, ch, ri, n2, i2, ad2, "bold_list", base_plain=rj)
            emit("P", it, ci, ca, n3, i3, ad3, "ital_num", base_plain=ch)

    print(f"\n{'cond':6}{'valid':>8}{'excl':>8}{'excl rate':>9}")
    for c in "ABCP":
        t = kept[c] + excl[c]
        print(f"{c:6}{kept[c]:>8}{excl[c]:>8}{excl[c]/max(t,1):>9.1%}")
    print(f"\nreasons for exclusion (a pair may count under more than one)")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16}{v:>6}")
    print(f"\ninvariant violations: {bad_invariant}  ->  {a.out}")


if __name__ == "__main__":
    main()
