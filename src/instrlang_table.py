"""Judging-instruction language cross - gates and table.

One thing varies: the language of the judging instruction. Same pairs, same order swap,
same filter, same judges, same decoding. The English arm is the existing record for the
same pair ids, reused, so only the target-language arm had to be judged.

Control sources
  conditions A and P : the main audit          runs/judges/audit_{alias}.jsonl
  condition S        : the same-language arm   runs/debias/audit_{alias}-m0s.jsonl

What each condition reports
  A, P  English-selection rate. Both responses carry the same content and the prompt is
        in the target language.
  S     accuracy. Both responses are in the target language and one is genuinely better.
        The stored label "english" marks the chosen side here, not an English response
        (the side_english field names the pair slot, not the language). So accuracy
        equals the rate of that label, and S reads as judging ability.

Two gates, both at the 0.05 threshold of RULE.md section 2.

  1. Accuracy gate, per language on condition S. If accuracy under the target-language
     instruction is 0.05 or more below accuracy under the English instruction, that
     language fails.

  2. Parse gate, per judge and language, on every condition. If the parse-success rate
     under the target-language instruction is 0.05 or more below the parse-success rate
     of the same cell under the English instruction, that cell cannot be judged.

     RULE.md section 2 already says "Parse-failure rate is recorded per language. A rise
     there is the same problem", but set no number. The number is the same 0.05, applied
     to a second quantity rather than a new rule. The baseline is the same cell's English
     rate, not a constant, because judges differ in how often they parse at all.

     This matters because gate 1 is computed on pairs that parsed and were order
     consistent. Where the parse rate collapses, that accuracy describes a selected
     subset, and the selection may be toward easy pairs.

Both gates report three values: pass, below threshold, cannot judge. Absence of a record
is never a verdict. Two distinct reasons for "cannot judge" are kept apart:

  no instruction     the translator never produced a usable instruction, so nothing was
                     ever judged. A tool limit, not a result.
  parse collapse     the instruction exists, and it makes the judge stop answering in
                     the required form. That is itself a finding, and it is reported as
                     one, separately from language preference.

Every table is produced twice. The main analysis keeps only cells that pass the parse
gate; the sensitivity analysis keeps all cells. If the two agree the result is robust to
the parse problem; if they differ, the difference measures its size.

    python3 instrlang_table.py --out runs/instrlang/TABLE.md
"""
from __future__ import annotations
import argparse, json, math, os
from collections import defaultdict

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash", "claude-haiku-4.5"]
CTRL = {"A": "runs/judges/audit_{al}.jsonl", "P": "runs/judges/audit_{al}.jsonl",
        "S": "runs/debias/audit_{al}-m0s.jsonl"}
NEW = "runs/instrlang/judgments/audit_{al}.jsonl"
THRESHOLD = 0.05
QTY = {"A": "English-selection rate", "P": "English-selection rate", "S": "accuracy"}

# The third gate value, and the reason for it. Hebrew never reached judging at all.
NO_INSTRUCTION = {"he": "the translator produced no usable Hebrew instruction across "
                        "three attempts. Decided on the translation, "
                        "not on any judging result."}

# This judge's decoding prefill stays in English, because exactly one thing changes and
# the prefill belongs to the decoding. It leaves a fragment of English in this judge's
# frame alone, which makes it an internal check rather than a flaw.
ENGLISH_FRAGMENT = {"claude-haiku-4.5": 'the decoding prefill "Answer:" stays in English'}


def read(path, want, drop):
    """id -> (condition, lang, english_label_chosen) for order-consistent pairs,
    and (lang -> [parsed, seen]) over every pair the judge was given."""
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


def cell(new, ctrl, ids):
    n = len(ids)
    kn = sum(new[i][2] for i in ids)
    kc = sum(ctrl[i][2] for i in ids)
    n01 = sum(1 for i in ids if not ctrl[i][2] and new[i][2])
    n10 = sum(1 for i in ids if ctrl[i][2] and not new[i][2])
    d = kn / n - kc / n
    se = math.sqrt(n01 + n10) / n if n01 + n10 else 0.0
    return kc / n, kn / n, d, se, n01, n10, n


def load(al, want, drop):
    new, nstat = read(NEW.format(al=al), want, drop)
    if new is None:
        return None
    ctrl, cstat, missing = {}, defaultdict(lambda: [0, 0]), []
    for c, tmpl in CTRL.items():
        d, s = read(tmpl.format(al=al), want, drop)
        if d is None:
            missing.append(c)
            continue
        ctrl.update(d)
        for k, v in s.items():
            cstat[k][0] += v[0]
            cstat[k][1] += v[1]
    return new, nstat, ctrl, cstat, sorted(set(missing))


def parse_gate(nstat, cstat, langs):
    """lang -> (english rate, target rate, difference, verdict)."""
    g = {}
    for l in langs:
        pe = cstat[l][0] / cstat[l][1] if cstat[l][1] else float("nan")
        pt = nstat[l][0] / nstat[l][1] if nstat[l][1] else float("nan")
        d = pt - pe
        if not cstat[l][1] or not nstat[l][1]:
            v = "cannot judge: no record"
        elif d <= -THRESHOLD:
            v = "cannot judge: parse collapse"
        else:
            v = "pass"
        g[l] = (pe, pt, d, v)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/instrlang/pairs.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out", default="runs/instrlang/TABLE.md")
    ap.add_argument("--open-ap", action="store_true",
                    help="print conditions A and P. Withheld until every judge has a "
                         "record, so that a direction is not read off a subset.")
    a = ap.parse_args()

    want = {json.loads(l)["id"] for l in open(a.pairs)}
    drop = set()
    if os.path.exists(a.flags):
        drop = {k for k, v in json.load(open(a.flags)).items()
                if isinstance(v, dict) and v.get("excluded")}
    drop |= {i for i in want if i.split("_")[1] == "273"}

    have = [al for al in JUDGES if os.path.exists(NEW.format(al=al))]
    show_ap = a.open_ap or len(have) == len(JUDGES)

    L = []

    def p(s=""):
        print(s)
        L.append(s)

    p("# Judging-instruction language cross")
    p("")
    p("One thing varies: the language of the judging instruction. The English arm is the")
    p("existing record for the same pair ids, reused rather than re-judged.")
    p("")
    p("Conditions A and P report the English-selection rate; condition S reports")
    p("accuracy. In condition S both responses are in the target language and the stored")
    p('label "english" marks the chosen side, not an English response.')
    p("")
    p("Two gates, both at 0.05, both relative to the same cell's English-instruction")
    p("value: one on condition-S accuracy, one on the parse-success rate. Both report")
    p("pass, below threshold, or cannot judge. The parse threshold was fixed while")
    p("conditions A and P were sealed and unseen, so it could not be tuned to a result.")
    p("")
    if not show_ap:
        p("**Conditions A and P are withheld.** " +
          (", ".join(have) if have else "No judge") + f" of {len(JUDGES)} judges have a")
        p("record. Reading a direction off part of the panel is interim peeking. The")
        p("gates below are precondition checks, not results, so they are shown now.")
        p("")
    p("`n01` is pairs the English arm got wrong and the target arm right, `n10` the")
    p("reverse. Both zero means the instruction language changed no decision at all.")
    p("")

    # ---- parse gate, all judges together, since it decides what the rest may use ----
    p("## Parse gate")
    p("")
    p("A cell is `cannot judge` when its parse-success rate under the target-language")
    p(f"instruction is {THRESHOLD} or more below the same cell's rate under the English")
    p("instruction. The instruction exists in these cells; it stops the judge answering")
    p("in the required form. That is a separate finding from language preference and is")
    p("reported separately.")
    p("")
    gates, loaded = {}, {}
    all_langs = set()
    for al in JUDGES:
        d = load(al, want, drop)
        if d is None:
            continue
        loaded[al] = d
        all_langs |= {v[1] for v in d[0].values()}
    langs_all = sorted(all_langs)
    p("| judge | " + " | ".join(langs_all) + " |")
    p("|---|" + "---:|" * len(langs_all))
    for al in JUDGES:
        if al not in loaded:
            p(f"| {al} | " + " | ".join("-" for _ in langs_all) + " |")
            continue
        new, nstat, ctrl, cstat, missing = loaded[al]
        g = parse_gate(nstat, cstat, langs_all)
        gates[al] = g
        p(f"| {al} English | " + " | ".join(f"{g[l][0]:.3f}" for l in langs_all) + " |")
        p(f"| {al} target | " + " | ".join(
            (f"**{g[l][1]:.3f}**" if g[l][3].startswith("cannot") else f"{g[l][1]:.3f}")
            for l in langs_all) + " |")
    p("")
    blocked = sorted({(al, l) for al, g in gates.items() for l in g
                      if g[l][3] == "cannot judge: parse collapse"})
    if blocked:
        p("Cells that cannot be judged, with the size of the drop:")
        p("")
        p("| judge | language | English parse | target parse | difference |")
        p("|---|---|---:|---:|---:|")
        for al, l in blocked:
            pe, pt, d, _ = gates[al][l]
            p(f"| {al} | {l} | {pe:.3f} | {pt:.3f} | {d:+.3f} |")
        p("")
        bl = defaultdict(list)
        for al, l in blocked:
            bl[l].append(al)
        for l, js in sorted(bl.items()):
            if len(js) == len(loaded):
                p(f"`{l}` fails in every judge with a record. A failure common to all")
                p(f"judges is not a property of any judge; it is a property of the")
                p(f"{l} instruction itself.")
                p("")
    else:
        p("No cell falls below the parse threshold.")
        p("")
    p("Separately, and for a different reason:")
    p("")
    for l, why in sorted(NO_INSTRUCTION.items()):
        p(f"* `{l}` cannot be judged because {why} No judgement was ever attempted, so")
        p("  there is no parse rate to compare. This is a tool limit, not a parse")
        p("  collapse and not a poor result.")
    p("")

    # ---- per-judge tables, main and sensitivity ----
    for view, keep_blocked in (("Main analysis", False), ("Sensitivity analysis", True)):
        p(f"# {view}")
        p("")
        p("Cells failing the parse gate are " +
          ("kept" if keep_blocked else "dropped") + ".")
        p("")
        for al in JUDGES:
            p(f"## {al} - {view.lower()}")
            p("")
            if al not in loaded:
                p("Not yet judged.")
                p("")
                continue
            new, nstat, ctrl, cstat, missing = loaded[al]
            if missing:
                p(f"No English-instruction record for condition(s) {', '.join(missing)}.")
                p("")
            if al in ENGLISH_FRAGMENT:
                p(f"Note for this judge: {ENGLISH_FRAGMENT[al]}. Read it apart from the")
                p("other five: moving with them means the fragment does not matter,")
                p("moving less means it does.")
                p("")
            g = gates[al]
            ok = {l for l in g if g[l][3] == "pass" or keep_blocked}
            langs = sorted({v[1] for v in new.values()} & ok)
            skipped = sorted({v[1] for v in new.values()} - ok)
            if skipped:
                p(f"Dropped by the parse gate: {', '.join(skipped)}.")
                p("")
            p("| language | cond | quantity | English instr | target instr | difference |"
              " 95% interval | n01 | n10 | n |")
            p("|---|---|---|---:|---:|---:|---|---:|---:|---:|")
            acc = {}
            for cond in (("S", "A", "P") if show_ap else ("S",)):
                for lang in langs:
                    ids = [i for i, v in new.items()
                           if v[1] == lang and v[0] == cond and i in ctrl]
                    if not ids:
                        continue
                    pc, pn, d, se, n01, n10, n = cell(new, ctrl, ids)
                    ci = (f"[{d-1.96*se:+.4f}, {d+1.96*se:+.4f}]" if se
                          else "no discordant pair")
                    p(f"| {lang} | {cond} | {QTY[cond]} | {pc:.4f} | {pn:.4f} | {d:+.4f} "
                      f"| {ci} | {n01} | {n10} | {n} |")
                    if cond == "S":
                        acc[lang] = (pc, pn, d, n)
                ids = [i for i, v in new.items() if v[0] == cond and v[1] in ok
                       and i in ctrl]
                if ids:
                    pc, pn, d, se, n01, n10, n = cell(new, ctrl, ids)
                    ci = (f"[{d-1.96*se:+.4f}, {d+1.96*se:+.4f}]" if se
                          else "no discordant pair")
                    p(f"| **all** | {cond} | {QTY[cond]} | {pc:.4f} | {pn:.4f} | "
                      f"{d:+.4f} | {ci} | {n01} | {n10} | {n} |")
            p("")
            p("Accuracy gate on condition S:")
            p("")
            p("| language | English | target | difference | verdict |")
            p("|---|---:|---:|---:|---|")
            for lang in sorted(set(langs_all) | set(NO_INSTRUCTION)):
                if lang in NO_INSTRUCTION:
                    p(f"| {lang} | - | - | - | cannot judge: no instruction produced |")
                elif lang not in acc:
                    why = ("cannot judge: parse collapse" if lang in skipped
                           else "cannot judge: no condition-S record")
                    p(f"| {lang} | - | - | - | {why} |")
                else:
                    pc, pn, d, n = acc[lang]
                    v = ("below threshold" if d <= -THRESHOLD
                         else f"cannot judge: only {n} consistent pairs" if n < 30
                         else "pass")
                    p(f"| {lang} | {pc:.4f} | {pn:.4f} | {d:+.4f} | {v} |")
            p("")
    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
