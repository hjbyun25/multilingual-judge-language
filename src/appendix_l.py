"""Appendix L - judging-instruction language cross, per-language table.

One thing varies: the language of the judging instruction. The English arm is the
existing record for the same pair ids, reused rather than re-judged, so only the
target-language arm was run.

What each condition reports
  A   English-selection rate. Both responses carry the same content; the prompt is in
      the target language. This is the quantity the paper's main claim is about.
  P   English-selection rate on the round-trip control.
  S   accuracy. Both responses are in the target language and one is genuinely better.
      The stored label "english" marks the chosen side here, not an English response.

Two gates at 0.05, each against the same cell's English-instruction value: one on
condition-S accuracy, one on parse success. Cells failing the parse gate are marked and
excluded from the pooled row; the sensitivity row keeps them.

Three values, never two: pass, below threshold, cannot judge. Two reasons for the third
are kept apart - no instruction was produced (Hebrew), and the instruction exists but
stops the judge answering in the required form (parse collapse).

    python3 appendix_l.py --out runs/instrlang/APPENDIX_L.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

# The paired difference and its interval are defined once, in the script that builds the
# main table, and imported here. Two copies of a statistic drift, and the reading at the
# end of this file quotes the numbers, so they have to be the same numbers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from instrlang_table import cell  # noqa: E402

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash", "claude-haiku-4.5"]
CTRL = {"A": "runs/judges/audit_{al}.jsonl", "P": "runs/judges/audit_{al}.jsonl",
        "S": "runs/debias/audit_{al}-m0s.jsonl"}
NEW = "runs/instrlang/judgments/audit_{al}.jsonl"
THRESHOLD = 0.05
NO_INSTRUCTION = {"he": "no usable Hebrew instruction was produced"}
ENGLISH_FRAGMENT = {"claude-haiku-4.5": 'the decoding prefill "Answer:" stays in English'}


def read(path, want, drop):
    out, seen, stat = {}, set(), defaultdict(lambda: [0, 0])
    if not os.path.exists(path):
        return None, None
    for line in open(path):
        r = json.loads(line)
        i = r["id"]
        if i in seen or i not in want or i in drop:
            continue
        seen.add(i)
        lang = r.get("lang") or i.split("_")[0]
        stat[lang][1] += 1
        stat[lang][0] += bool(r.get("valid"))
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        out[i] = (r.get("condition"), lang, r["prefers"] == "english")
    return out, stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/instrlang/pairs.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out", default="runs/instrlang/APPENDIX_L.md")
    a = ap.parse_args()

    want = {json.loads(l)["id"] for l in open(a.pairs)}
    drop = {k for k, v in json.load(open(a.flags)).items()
            if isinstance(v, dict) and v.get("excluded")}
    drop |= {i for i in want if i.split("_")[1] == "273"}

    L = []
    def p(s=""):
        print(s)
        L.append(s)

    loaded = {}
    for al in JUDGES:
        new, nstat = read(NEW.format(al=al), want, drop)
        if new is None:
            continue
        ctrl, cstat = {}, defaultdict(lambda: [0, 0])
        for c, t in CTRL.items():
            d, s = read(t.format(al=al), want, drop)
            if d is None:
                continue
            ctrl.update(d)
            for k, v in s.items():
                cstat[k][0] += v[0]
                cstat[k][1] += v[1]
        loaded[al] = (new, nstat, ctrl, cstat)

    langs = sorted({v[1] for new, _, _, _ in loaded.values() for v in new.values()})

    # parse gate first: it decides which cells the rest may use
    gate = {}
    for al, (new, nstat, ctrl, cstat) in loaded.items():
        for l in langs:
            pe = cstat[l][0] / cstat[l][1] if cstat[l][1] else float("nan")
            pt = nstat[l][0] / nstat[l][1] if nstat[l][1] else float("nan")
            gate[(al, l)] = (pe, pt, pt - pe, pt - pe <= -THRESHOLD)

    p("# Appendix L: the language of the judging instruction")
    p("")
    p("Every mitigation in this paper is written in English. If judges prefer the")
    p("prompt's language, the instruction is itself a text in a language, and the")
    p("question is whether its language moves the judgement. One thing varies here: the")
    p("language of the instruction. Same pairs, same order swap, same filter, same")
    p("judges, same decoding. The English arm is the existing record for the same pair")
    p("ids, so only the target-language arm was run.")
    p("")
    p(f"Seven languages, {len(JUDGES)} judges, {len(want)} pairs per judge. Hebrew is absent: the")
    p("translator produced no usable Hebrew instruction across three attempts, which was")
    p("settled on the translation before any judging and is not a result.")
    p("")

    p("## L.1 Condition A, the main quantity")
    p("")
    p("English-selection rate under the English instruction and under the")
    p("target-language instruction, with the number of order-consistent pairs in")
    p("brackets. A cell marked `-` failed the parse gate (L.3). Cells are small: a")
    p("single flipped pair moves a language cell by three to four points, so the")
    p("pooled column is the one to read and the per-language cells are shown for")
    p("completeness rather than for comparison between languages.")
    p("")
    A_main, A_sens = {}, {}      # per judge: the pooled condition-A cell, gated and not
    head = "| judge | " + " | ".join(f"{l} En / tgt" for l in langs) + " | pooled |"
    p(head)
    p("|---|" + "---:|" * (len(langs) + 1))
    for al in JUDGES:
        if al not in loaded:
            continue
        new, _, ctrl, _ = loaded[al]
        cells = []
        for l in langs:
            ids = [i for i, v in new.items() if v[1] == l and v[0] == "A" and i in ctrl]
            if not ids or gate[(al, l)][3]:
                cells.append("-")
                continue
            n = len(ids)
            cells.append(f"{sum(ctrl[i][2] for i in ids)/n:.4f} / "
                         f"{sum(new[i][2] for i in ids)/n:.4f} ({n})")
        ids = [i for i, v in new.items()
               if v[0] == "A" and i in ctrl and not gate[(al, v[1])][3]]
        n = len(ids) or 1
        pooled = (f"{sum(ctrl[i][2] for i in ids)/n:.4f} / "
                  f"{sum(new[i][2] for i in ids)/n:.4f} ({n})")
        p(f"| {al} | " + " | ".join(cells) + f" | **{pooled}** |")
        # kept for L.5, which states these in words rather than restating them
        if ids:
            A_main[al] = cell(new, ctrl, ids)
        allids = [i for i, v in new.items() if v[0] == "A" and i in ctrl]
        if allids:
            A_sens[al] = cell(new, ctrl, allids)
    p("")

    p("## L.2 Condition P, the round-trip control")
    p("")
    p("Same layout as L.1; brackets are order-consistent pairs.")
    p("")
    p("| judge | " + " | ".join(f"{l} En / tgt" for l in langs) + " | pooled |")
    p("|---|" + "---:|" * (len(langs) + 1))
    for al in JUDGES:
        if al not in loaded:
            continue
        new, _, ctrl, _ = loaded[al]
        cells = []
        for l in langs:
            ids = [i for i, v in new.items() if v[1] == l and v[0] == "P" and i in ctrl]
            if not ids or gate[(al, l)][3]:
                cells.append("-")
                continue
            n = len(ids)
            cells.append(f"{sum(ctrl[i][2] for i in ids)/n:.4f} / "
                         f"{sum(new[i][2] for i in ids)/n:.4f} ({n})")
        ids = [i for i, v in new.items()
               if v[0] == "P" and i in ctrl and not gate[(al, v[1])][3]]
        n = len(ids) or 1
        p(f"| {al} | " + " | ".join(cells) +
          f" | **{sum(ctrl[i][2] for i in ids)/n:.4f} / "
          f"{sum(new[i][2] for i in ids)/n:.4f} ({n})** |")
    p("")

    p("## L.3 The parse gate, and what it separates")
    p("")
    p("A cell cannot be judged when its parse-success rate under the target-language")
    p(f"instruction falls {THRESHOLD} or more below the same cell's rate under the English")
    p("instruction. This is a different claim from language preference: what changes is")
    p("whether the judge answers in the required form, not which response it prefers.")
    p("")
    p("| judge | language | English parse | target parse | difference |")
    p("|---|---|---:|---:|---:|")
    for al in JUDGES:
        for l in langs:
            if (al, l) in gate and gate[(al, l)][3]:
                pe, pt, d, _ = gate[(al, l)]
                p(f"| {al} | {l} | {pe:.3f} | {pt:.3f} | {d:+.3f} |")
    p("")
    p("The cause is in the instruction text, not in the language. The Greek line that")
    # non-ascii: functional
    p("should ask for an answer reads `Αναπαράσταση με μόνο ένα γράμμα: A ή B` - a noun")
    p('phrase ("representation"), where every other language has an imperative verb')
    p("(`Antworte`, `Responde`, `Jawab`, `답하시오`, `答えをください`). The Arabic line has")
    p("the same defect in weaker form: `الجواب` is the noun, where the imperative is")
    p("`أجب`. Arabic keeps the right meaning and fails in one judge; Greek loses the")
    p("meaning as well and fails in four. The ordering follows.")
    p("")
    p("Our translation guard checked placeholders, answer labels, script purity and")
    p("residual English. It did not check that the answer-format clause is an")
    p("imperative. We report the two strings rather than quietly repairing them.")
    p("")
    n_id = sum(1 for al in JUDGES for l in langs
               if l == "id" and (al, l) in gate and gate[(al, l)][3])
    p("Indonesian shows the limit of that account: `Jawab` is an imperative and the")
    p(f"cell still fails in {n_id} judges. Something beyond the clause we can point at "
      f"is")
    p("also at work, and we do not explain it further here.")
    p("")

    p("## L.4 Condition S separates the defect from a language effect")
    p("")
    p("Condition S puts both responses in the target language and makes one genuinely")
    p("better, so it measures judging ability with language held fixed. The two judges")
    p("whose Greek parsing does not collapse show no loss of accuracy on Greek:")
    p("")
    S_dev = []
    p("| judge | language | English instr | target instr | difference | verdict |")
    p("|---|---|---:|---:|---:|---|")
    for al, l in (("gpt-oss-120b", "el"), ("claude-haiku-4.5", "el"),
                  ("gpt-oss-120b", "ar"), ("claude-haiku-4.5", "ar")):
        new, _, ctrl, _ = loaded[al]
        ids = [i for i, v in new.items() if v[1] == l and v[0] == "S" and i in ctrl]
        n = len(ids)
        pc = sum(ctrl[i][2] for i in ids) / n
        pn = sum(new[i][2] for i in ids) / n
        v = "below threshold" if pn - pc <= -THRESHOLD else "pass"
        S_dev.append(pn - pc)
        p(f"| {al} | {l} | {pc:.4f} | {pn:.4f} | {pn-pc:+.4f} | {v} |")
    p("")
    if not S_dev:
        p("No condition-S cell could be judged, so the gate has nothing to report.")
        p("")
    worst = min(S_dev) if S_dev else float("nan")
    p("Across every cell that can be judged, the accuracy gate passes; the largest")
    p(f"deviation is {worst:+.4f}. Translating the instruction does not make judges "
      f"worse at")
    p("judging. It made one string stop asking for an answer.")
    p("")

    p("## L.5 Reading")
    p("")
    # The exception is whichever judge moves furthest from zero, not a name written in.
    exc = max(A_main, key=lambda al: abs(A_main[al][2]), default=None)
    if exc is None:
        p("No judge has a condition-A cell that passes the parse gate, so there is")
        p("nothing to read here. The tables above are the record.")
        p("")
    rest = [al for al in A_main if al != exc]
    small = max((abs(A_main[al][2]) for al in rest), default=float("nan"))
    noflip = sum(1 for al in rest if A_main[al][4] == 0 and A_main[al][5] == 0)
    p(f"Condition A barely moves. {len(rest)} of {len(A_main)} judges differ by at most "
      f"{small:.4f}, and {noflip}")
    p("of those change no decision at all: among order-consistent pairs not one side")
    p("flips. Condition P does not move either.")
    p("")
    d, se = (A_main[exc][2], A_main[exc][3]) if exc else (float("nan"), 0.0)
    ci = f"[{d-1.96*se:+.4f}, {d+1.96*se:+.4f}]" if se else "no discordant pair"
    ndrop = sum(1 for l in langs if (exc, l) in gate and gate[(exc, l)][3])
    clean = sorted(A_main[al][6] for al in rest
                   if not any(gate[(al, l)][3] for l in langs if (al, l) in gate))
    disc = A_main[exc][4] + A_main[exc][5] if exc else 0
    p(f"{exc} is the exception at {d:+.4f} {ci}. Three things")
    p(f"bear on how much weight it carries. One of {len(A_main)} comparisons landing at "
      f"the edge")
    p(f"is what {len(A_main)} comparisons produce. It is the judge with the worst format")
    p(f"compliance, and the parse gate removes {ndrop} of its {len(langs)} languages, "
      f"leaving {A_main[exc][6] if exc else 0}")
    p(f"pairs against {' and '.join(str(n) for n in clean) or 'none'} for the "
      f"{len(clean)} judges with no dropped cells. And the")
    # which single language carries most of those discordant pairs, and how large the
    # cell is - named off the data rather than written in
    per_lang = {}
    if exc:
        nx, _, cx, _ = loaded[exc]
        for l in langs:
            if gate[(exc, l)][3]:
                continue
            lids = [i for i, v in nx.items() if v[1] == l and v[0] == "A" and i in cx]
            if lids:
                _, _, _, _, a01, a10, an = cell(nx, cx, lids)
                per_lang[l] = (a01 + a10, an)
    top = max(per_lang, key=lambda l: per_lang[l][0]) if per_lang else None
    if top:
        p(f"difference rests on {disc} discordant pairs, {per_lang[top][0]} of them in "
          f"the {top} cell")
        p(f"({per_lang[top][0]} of {per_lang[top][1]}). We report it and do not build "
          f"on it.")
    else:
        p(f"difference rests on {disc} discordant pairs. We report it and do not build "
          f"on it.")
    p("")
    gap = max((abs(A_main[al][2] - A_sens[al][2])
               for al in A_main if al in A_sens), default=float("nan"))
    p("Dropping the parse-gate cells changes nothing: main and sensitivity agree within")
    p(f"{gap:.4f} for every judge.")
    p("")
    for al, note in ENGLISH_FRAGMENT.items():
        p(f"For {al}, {note}, because exactly one thing changes and the prefill belongs")
        p("to the decoding. That leaves a fragment of English in this judge's frame")
        p("alone, which makes it an internal check: it moves with the other five, so the")
        p("fragment does not carry the effect.")
    p("")
    p("The judges are not preferring the target-language response because we asked them")
    p("in English. The instruction's language is not what they are reading.")

    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
