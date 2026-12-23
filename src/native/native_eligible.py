"""Eligibility screening for native-speaker data pairs. The rules follow
Appendix E of the paper.

Do not re-implement. Import the judge, the sentence splitter and the judging
prompt, all of them:
    lid.LangID              GlotLID language judge
    gen_conditions.SENT     sentence-splitting regex
    audit.PROMPT            judging prompt (for measuring length)

Output:
    runs/native/kudge/pairs_eligible.jsonl
    runs/native/mmeval/pairs_eligible.jsonl
    runs/native/ELIGIBILITY.txt      number dropped per rule
"""
from __future__ import annotations

import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

# Find the directory that holds the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy it is the same directory as this
# file; in the public copy it is one level up. The same code has to run in both
# arrangements, otherwise the copies drift apart.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory containing "
                     "gen_conditions.py. Run this from the same directory as "
                     "the shared modules, or from below it.")
sys.path.insert(0, str(_HERE))

import lid
from gen_conditions import SENT
from audit import PROMPT

OUT = Path("runs/native")
MAXTOK = 12288
LANG_MIN = 0.80
MIN_LETTERS = 10          # a decision I added myself, written down in 2.1
PER_LANG_MIN = 30
TOKENIZER = "/path/to/Qwen2.5-32B-Instruct"

# Languages whose GlotLID label is missing from lid.GLOT_TO_ISO get an alias
# here, and only here. lid.py is a module the main experiment uses as well, so
# we do not touch it.
#
# For a macrolanguage we put in the full set of member codes. Putting in only
# the codes we happened to observe would be fitting the rule to the result, so
# we use the ISO 639-3 member list as it stands.
# Because this table was incomplete, 82 of the 230 LLMBar Arabic
# pairs were dropped as "not Arabic". The labels were ary (Moroccan) 32, ars
# (Najdi) 13, arz (Egyptian) 10, acm (Mesopotamian) 4 -- every one of them
# Arabic. Measuring the Arabic-script character ratio directly, the median for
# chosen is 1.000 and only 5 of the 230 pairs fall below 0.5. That is, the
# translation succeeded and the table was wrong. We had already put aliases in
# for ca and for the Chinese variants, and left out only Arabic.
ARA = {  # ISO 639-3, the members of macrolanguage ara
    "ara", "arb", "aao", "abh", "abv", "acm", "acq", "acw", "acx", "acy",
    "adf", "aeb", "aec", "afb", "ajp", "apc", "apd", "arq", "ars", "ary",
    "arz", "auz", "avl", "ayh", "ayl", "ayn", "ayp", "bbz", "pga", "shu",
    "ssh",
}
ZHO = {  # ISO 639-3, the members of macrolanguage zho
    "zho", "cmn", "cdo", "cjy", "cnp", "cpx", "csp", "czh", "czo", "gan",
    "hak", "hsn", "lzh", "mnp", "nan", "wuu", "yue",
}
ISO_ALIAS = {
    "ko": {"ko", "kor"},
    "ja": {"ja", "jpn"},
    "es": {"es", "spa"},
    "ru": {"ru", "rus"},
    "de": {"de", "deu"},
    "fr": {"fr", "fra"},
    "zh": {"zh"} | ZHO,
    "ca": {"ca", "cat"},
    "ar": {"ar"} | ARA,
}

# --------------------------------------------------------------------------- #
# output-language specification keywords
# --------------------------------------------------------------------------- #
# Role names for the multi-turn transcript. Must match
# native_conditions.ROLE_TARGET.
ROLE = {
    "es": ("Usuario", "Asistente"),
    "de": ("Benutzer", "Assistent"),
    "fr": ("Utilisateur", "Assistant"),
    "ru": ("\u041f\u043e\u043b\u044c\u0437\u043e\u0432\u0430\u0442\u0435\u043b\u044c",
           "\u0410\u0441\u0441\u0438\u0441\u0442\u0435\u043d\u0442"),
    "ca": ("Usuari", "Assistent"),
    "zh": ("\u7528\u6237", "\u52a9\u624b"),
}


# non-ascii: functional
# The non-English text below is **pattern content, not commentary**. These are the
# keywords that mark a prompt as specifying its own output language. Escaping the
# characters would make the list unreadable, and a reader has to be able to check it,
# so the characters are kept as they are. Deliberately
# generous: a translation task and a "answer in X" instruction both have to be caught,
# and over-removing is better than leaving one in.
OUTLANG = [
    # (a) Korean
    r"(영어|한국어|국어|일본어|중국어|프랑스어|스페인어|독일어|러시아어|아랍어)\s*(으로|로)\s*(만\s*)?(답|대답|응답|작성|써|쓰|적|번역|설명|말|표현|요약)",
    r"(영어|한국어)\s*(으로|로)\s*(만|서)",
    r"(영어|한국어|일본어|중국어)\s*버전",
    r"in\s+English",
    r"English\s*(으로|로)",
    # (b) the request written in English
    r"\b(answer|respond|reply|write|explain|translate|summar(?:ise|ize)|output)\b[^.?!\n]{0,40}\bin\s+(English|Korean|Spanish|Russian|German|French|Chinese|Catalan|Japanese|Arabic)\b",
    r"\btranslate\b[^.?!\n]{0,40}\b(in)?to\s+(English|Korean|Spanish|Russian|German|French|Chinese|Catalan|Japanese|Arabic)\b",
    r"\bin\s+(English|Korean|Spanish|Russian|German|French|Chinese|Catalan)\s+(only|please)\b",
    # (c) Spanish / Catalan
    r"\ben\s+(ingl[eé]s|espa[nñ]ol|catal[aá]n|catal[aà]|angl[eè]s|espanyol|franc[eé]s|franc[eè]s|alem[aá]n|alemany|ruso|rus|chino|xin[eè]s)\b",
    r"\b(responde|contesta|escribe|resume|explica|traduce|respon|escriu|tradueix)\b[^.?!\n]{0,40}\b(en|al|a)\s+(ingl[eé]s|espa[nñ]ol|catal[aá]n|catal[aà]|angl[eè]s)",
    r"\btraduce\s+(al|a)\s",
    r"\btradueix\s+(al|a)\s",
    # (d) German
    r"\bauf\s+(Englisch|Deutsch|Spanisch|Franz[oö]sisch|Russisch|Chinesisch|Katalanisch)\b",
    r"\b(antworte|schreibe|erkl[aä]re|[uü]bersetze|fasse)\b[^.?!\n]{0,40}\bauf\s+(Englisch|Deutsch)",
    r"\b[uü]bersetze\b[^.?!\n]{0,40}\b(ins|auf)\s",
    # (e) French
    r"\ben\s+(anglais|fran[cç]ais|espagnol|allemand|russe|chinois|catalan)\b",
    r"\b(r[eé]ponds?|r[eé]pondez|[eé]cris|[eé]crivez|explique|traduis|traduisez|r[eé]sume)\b[^.?!\n]{0,40}\ben\s+(anglais|fran[cç]ais)",
    r"\btraduis(ez)?\b[^.?!\n]{0,40}\ben\s",
    # (f) Russian
    r"(на|по)[\s-](английском|русском|немецком|французском|испанском|китайском|каталанском)",
    r"по-(английски|русски|немецки|французски|испански)",
    r"\bпереведи(те)?\b[^.?!\n]{0,40}\bна\s",
    r"\b(ответь|ответьте|напиши|напишите|объясни)\b[^.?!\n]{0,40}\bна\s+(английском|русском)",
    # (g) Chinese
    r"用\s*(英语|英文|中文|汉语|漢語|日语|法语|德语|西班牙语|俄语|加泰罗尼亚语)",
    r"(英语|英文|中文|汉语)\s*(回答|作答|回复|回覆|撰写|撰寫|写|書寫|说明|翻译|翻譯)",
    r"(翻译|翻譯)\s*成",
    r"請?用(英文|中文)",
]
OUTLANG_RE = [re.compile(p, re.IGNORECASE) for p in OUTLANG]

# --------------------------------------------------------------------------- #
# 2.1 removing code and math
# --------------------------------------------------------------------------- #
FENCE = re.compile(r"^[ \t]*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`\n]*`")
MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)


def strip_code_math(text: str) -> list[str]:
    """Drop fenced blocks and indented code lines, and return the list of
    lines with inline code and math erased."""
    text = MATH.sub(" ", text)
    out, infence = [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            infence = not infence
            continue
        if infence:
            continue
        if re.match(r"^[ \t]{4,}\S", line):
            continue
        out.append(INLINE_CODE.sub(" ", line))
    return out


def n_letters(s: str) -> int:
    return sum(1 for ch in s if unicodedata.category(ch).startswith("L"))


def lang_share(text: str, iso: str, detect) -> tuple[float, float, int, int]:
    """Character share of lines in the target language.

    (share, und_share, number of lines used, number of short lines excluded)

    Two corrections, made before any judging:

    (1) Exclude und lines from the denominator. A line GlotLID refused to
        judge is not evidence of 'another language'. Section 2.1 already
        said "there is no language information, and yet und only inflates
        the denominator", but trying to block that problem with a length
        threshold was the wrong tool. Example: "4. Badalona - 215.848
        habitants", from a Catalan list of populations, came out as und and
        dragged the Catalan text down to 0.748.
    (2) If there is not a single line to judge, do not give share 0.0; judge
        the whole text once instead. 'There is no line to judge' is not 'the
        target language is 0%'. Chinese makes a complete question in 9
        characters, so it was caught by the short-line rule a lot.

    The length threshold (MIN_LETTERS) is **not touched**. Moving the
    threshold after seeing which pairs come back to life would be fitting it
    to the result. The two corrections above revive 7 pairs out of 1,165, and
    the R1 drops go 268 -> 261. They do not manufacture a conclusion.
    """
    ok = ISO_ALIAS.get(iso, {iso})
    num = den = und = 0
    used = short = 0
    for line in strip_code_math(text):
        L = n_letters(line)
        if L < MIN_LETTERS:
            if L > 0:
                short += 1
            continue
        lab = detect(line.strip())
        if lab == "und":
            und += L
            continue
        used += 1
        den += L
        if lab in ok:
            num += L
    if den == 0:
        whole = " ".join(l for l in strip_code_math(text) if l.strip())
        if n_letters(whole) == 0:
            return 0.0, 1.0, 0, short
        return (1.0 if detect(whole) in ok else 0.0), 0.0, 0, short
    return num / den, und / (und + den), used, short


def n_sents(text: str) -> int:
    return len([s for s in SENT.split(text) if s and s.strip()])


def load_rows(source: str = "native"):
    """With source="native", download KUDGE+MM-Eval; with "llmbar", read the
    forward translation. Either way the rows come back in the same shape, so
    there is only one loop that applies the rules."""
    if source == "llmbar":
        path = OUT / "llmbar" / "translated.jsonl"
        if not path.exists():
            raise SystemExit(f"[abort] No forward translation: {path.name}. "
                             f"Run llmbar_forward.py first.")
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    from datasets import load_dataset
    rows = []
    ku = load_dataset("HAERAE-HUB/KUDGE", "Pairwise")["test"]
    for i, r in enumerate(ku):
        rows.append(dict(dataset="kudge", lang="ko", pid=f"kudge_{i:04d}",
                         item=r["instruction"], prompt=r["instruction"],
                         chosen=r["chosen_response"], rejected=r["rejected_response"],
                         meta={"chosen_score": r["chosen_score"],
                               "rejected_score": r["rejected_score"]}))
    mm = load_dataset("prometheus-eval/MM-Eval", "default")["test"]
    # The prompt of MM-Eval chat is **always** a Python list stored as a
    # string (all 347 non-English rows). The element count is 1 for 177 rows,
    # 3 for 161 and 5 for 9; it is odd, so these are multi-turn dialogues
    # that start with a user turn and end with a user turn. chosen/rejected
    # are plain text. A literal "\n" sits inside them, so if you feed the
    # bracketed string to the translator whole, several sentences end up
    # inside one 'sentence' and the numbering count goes out of step -- this
    # actually caused a 33.7% pair loss and stopped the 2% gate. So we always
    # parse.
    #
    # We use the multi-turn data **as a transcript labelled with role names
    # in the target language**.
    #
    # At first we decided to use only single-turn data (to make the shape of
    # all three datasets uniform as "one user request"). But counting showed
    # that MM-Eval would keep **only 55 Spanish pairs**, with the other five
    # languages all falling below the 30-pair threshold. That would wipe out
    # the multilingual coverage which is the very reason this dataset is
    # here. So we changed the decision. This was at a point where judging had
    # not been run even once, and the reason for the change is not any result
    # value but the fact that no data would be left. Both decisions and their
    # numbers are stated here.
    #
    # Labelling the roles in English ("User:/Assistant:") mixes English into
    # a target-language prompt and contaminates the very manipulation we are
    # trying to measure. So we label them in the target language. Joining the
    # turns with no role marker at all is not used, because then whose turn
    # it is disappears. The element count is odd (1, 3, 5), so the dialogue
    # starts with a user turn and ends with a user turn. An even count means
    # that assumption is broken, so we drop the row.
    import ast
    n_multi = n_badparse = n_even = n_norole = 0
    for r in mm:
        if r["subset"] != "chat" or r["language"] == "en":
            continue
        raw = r["prompt"].strip()
        if raw.startswith("[") and raw.endswith("]"):
            try:
                turns = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                n_badparse += 1
                continue
            if not (isinstance(turns, list)
                    and all(isinstance(x, str) for x in turns)) or not turns:
                n_badparse += 1
                continue
        else:
            turns = [r["prompt"]]
        if len(turns) % 2 == 0:
            n_even += 1
            continue
        lang = r["language"]
        if len(turns) == 1:
            prompt = turns[0]
            meta = {"n_turns": 1}
        else:
            if lang not in ROLE:
                n_norole += 1
                continue
            u, asst = ROLE[lang]
            prompt = "\n\n".join(
                f"{u if k % 2 == 0 else asst}: {t}" for k, t in enumerate(turns))
            n_multi += 1
            # Keep the raw turns separately. The role names are **not left
            # to the translation**. If you hand "Usuario: ..." to the
            # translator whole, it sees the role name as a label and drops
            # it. In fact, of the 104 multi-turn pairs only 46 still had an
            # English role name left in X1. Then X0 has a role marker and X1
            # does not, so the manipulation in X1-X0 is no longer the
            # 'question language' alone. So we translate only the body of
            # each turn and attach the role names when assembling, matched to
            # the language (target language for X0, English for X1).
            meta = {"n_turns": len(turns), "turns": list(turns),
                    "roles": [("user" if k % 2 == 0 else "assistant")
                              for k in range(len(turns))]}
        rows.append(dict(dataset="mmeval", lang=lang,
                         pid=f"mmeval_{lang}_{r['id']}",
                         item=prompt, prompt=prompt,
                         chosen=r["chosen"], rejected=r["rejected"],
                         meta=meta))
    print(f"[mmeval] rows used as a transcript {n_multi}, "
          f"rows dropped for an even element count {n_even}, "
          f"languages not in the role-name table {n_norole}, "
          f"list parse failures {n_badparse}")
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="native", choices=["native", "llmbar"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows(a.source)
    DATASETS = (["llmbar"] if a.source == "llmbar" else ["kudge", "mmeval"])
    print(f"{len(rows)} pairs to screen: "
          + ", ".join(f"{k} {v}" for k, v in
                      sorted(collections.Counter(r['dataset'] for r in rows).items())))

    detect = lid.LangID()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    drop = collections.Counter()
    drop_by = collections.defaultdict(collections.Counter)
    keep = []
    diag = []
    for r in rows:
        key = (r["dataset"], r["lang"])
        # 2.1 language check
        shares = {}
        bad_field = None
        for f in ("prompt", "chosen", "rejected"):
            sh, und, used, short = lang_share(r[f], r["lang"], detect)
            shares[f] = dict(share=round(sh, 4), und=round(und, 4),
                             lines=used, short=short)
            if sh < LANG_MIN and bad_field is None:
                bad_field = f
        diag.append(dict(pid=r["pid"], lang=r["lang"], shares=shares))
        if bad_field:
            drop["R1_language"] += 1
            drop_by[key]["R1_language"] += 1
            continue
        # 2.2 output-language specification
        hit = next((p.pattern for p in OUTLANG_RE if p.search(r["prompt"])), None)
        if hit:
            drop["R2_outlang"] += 1
            drop_by[key]["R2_outlang"] += 1
            continue
        # 2.3 sentence count
        nc, nr = n_sents(r["chosen"]), n_sents(r["rejected"])
        if nc < 2 or nr < 2:
            drop["R3_sentences"] += 1
            drop_by[key]["R3_sentences"] += 1
            continue
        # 2.4 length (measured on condition S)
        p = PROMPT.format(prompt=r["prompt"], a=r["chosen"], b=r["rejected"])
        full = tok.apply_chat_template([{"role": "user", "content": p}],
                                       tokenize=False, add_generation_prompt=True)
        ntok = len(tok(full, add_special_tokens=False)["input_ids"])
        if ntok > MAXTOK:
            drop["R4_length"] += 1
            drop_by[key]["R4_length"] += 1
            continue
        r = dict(r)
        r["n_sents"] = [nc, nr]
        r["tok_S"] = ntok
        r["lang_share"] = {f: shares[f]["share"] for f in shares}
        keep.append(r)

    # 2.5 minimum size per language (MM-Eval only)
    MULTI = {"mmeval", "llmbar"}      # applied only to multi-language data
    per = collections.Counter(r["lang"] for r in keep if r["dataset"] in MULTI)
    thin = sorted(l for l, n in per.items() if n < PER_LANG_MIN)
    before = len(keep)
    keep = [r for r in keep if not (r["dataset"] in MULTI and r["lang"] in thin)]
    drop["R5_thin_lang"] = before - len(keep)

    for ds in DATASETS:
        sub = [r for r in keep if r["dataset"] == ds]
        d = OUT / ds
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "pairs_eligible.jsonl", "w") as fh:
            for r in sub:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = []
    w = lines.append
    w("Pair eligibility screening results -- "
      "rules, in the order applied")
    w("")
    w(f"{len(rows)} pairs screened")
    for k in ("R1_language", "R2_outlang", "R3_sentences", "R4_length", "R5_thin_lang"):
        w(f"  dropped {k:14s} {drop[k]:5d}")
    w(f"  passed                 {len(keep):5d}")
    w("")
    w("By dataset and language")
    for ds in DATASETS:
        sub = [r for r in keep if r["dataset"] == ds]
        w(f"  {ds}: passed {len(sub)} pairs, "
          f"clusters (instructions) {len({r['item'] for r in sub})}")
        kept = collections.Counter(r["lang"] for r in sub)
        for lang in sorted({l for d, l in drop_by if d == ds} | set(kept)):
            dd = drop_by[(ds, lang)]
            w(f"    {lang:4s} passed {kept.get(lang,0):4d}  "
              + "  ".join(f"{k.split('_')[0]} {dd[k]}" for k in
                          ("R1_language","R2_outlang","R3_sentences","R4_length")))
    if thin:
        w(f"  languages dropped for having fewer than 30 pairs: "
          f"{', '.join(thin)}")
    else:
        w("  no language dropped for having fewer than 30 pairs")
    w("")
    w("Language-check diagnostics (character share of target language)")
    for ds in DATASETS:
        ids = {r["pid"] for r in rows if r["dataset"] == ds}
        sel = [d for d in diag if d["pid"] in ids]
        for f in ("prompt", "chosen", "rejected"):
            v = sorted(d["shares"][f]["share"] for d in sel)
            u = sorted(d["shares"][f]["und"] for d in sel)
            if not v:
                continue
            q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))]
            w(f"  {ds:7s} {f:9s} share median {q(v,0.5):.3f}  "
              f"5th pct {q(v,0.05):.3f}  min {v[0]:.3f}  |  "
              f"und median {q(u,0.5):.3f}  max {u[-1]:.3f}")
        short = sum(d["shares"][f]["short"] for d in sel for f in d["shares"])
        used = sum(d["shares"][f]["lines"] for d in sel for f in d["shares"])
        w(f"  {ds:7s} lines dropped as short {short}, "
          f"lines used for judging {used}")
    txt = "\n".join(lines) + "\n"
    name = "ELIGIBILITY.txt" if a.source == "native" else "ELIGIBILITY_llmbar.txt"
    (OUT / name).write_text(txt, encoding="utf-8")
    json.dump(diag, open(OUT / f"lang_diag_{a.source}.json", "w"),
              ensure_ascii=False)
    print(txt)


if __name__ == "__main__":
    main()
