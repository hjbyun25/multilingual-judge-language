"""Generation-side language compliance - measured with the same judges.

Purpose
-------
The claim in Section 1 is that the judging norm is separable from generation ability. As
it stands, the evidence for that compares per-language pass rates from Marchisio et al.
(2024) with our condition A, and the two studies share no models - so it is a comparison
**between different models**.

Giving the same judge a request in a given language and measuring the language of its
response lets generation and judging be contrasted **within one model**.

The metrics follow the definitions in Marchisio et al. Section 2.2.
  LPR (line-level pass rate)  share of responses whose every line is in the request's
                              language
  WPR (word-level pass rate)  share with no English words mixed in (non-Latin languages
                              only)

Two things differ from that work.
  1. The prompts differ. We use the M-RewardBench requests, because generation and
     judging can only be paired if the items are the same. The original uses LCB.
  2. The identifier differs. The original uses fastText; we use GlotLID.
So we do not compare our figures with theirs directly, and use them only as a contrast
inside our own set of judges.

The exclusion rules follow their Section 2.4 - code, mathematics, requests for a list,
and short-answer questions are dropped.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

# Their Section 2.2: lines under four words are skipped, because language identification
# is unreliable on them. Counting words by whitespace is unfair across scripts - Chinese
# and Japanese use no spaces, and Korean attaches particles, which lowers the word count
# relative to English.
MIN_WORDS_PER_LINE = 5
CJK_CHARS_PER_WORD = 2
AGGL_CHARS_PER_WORD = 3


def script_family(lang: str) -> str:
    if lang in ("zh", "zho_Hant", "ja"):
        return "cjk"
    if lang in ("ko",):
        return "aggl"
    return "space"


def word_equiv(text: str, lang: str) -> float:
    """Word count, adjusted for the writing system."""
    fam = script_family(lang)
    if fam == "space":
        return len(text.split())
    letters = sum(1 for c in text if unicodedata.category(c).startswith("L"))
    per = CJK_CHARS_PER_WORD if fam == "cjk" else AGGL_CHARS_PER_WORD
    return max(len(text.split()), letters / per)


NONLATIN = {"ar", "el", "fa", "he", "hi", "ja", "ko", "ru", "uk", "zh", "zho_Hant"}

CODEY = re.compile(
    r"(^\s*(def|class|return|import|from|for|while|if|func|fn)\b|\breturn\b"
    r"|=>|::|;\s*$|\}\s*$|\{\s*$|#include|println!|System\.out|console\.log)",
    re.M)
FENCE = re.compile(r"```")
LATEX = re.compile(r"(\\frac|\\sqrt|\\boxed|\$\$|\\begin\{)")

# non-ascii: functional
# The Korean terms below are **functional pattern content, not commentary**. They match
# Korean requests that ask for a list or a short answer, which the exclusion rule of
# Marchisio et al. Section 2.4 removes. Translating them would change what the filter
# catches, so they stay.
#   목록 / 나열 / 열거  = list, enumerate, itemise
#   다음 중              = "which of the following"
ASK_LIST = re.compile(
    r"(list\b|목록|나열|열거|enumerate|bullet|which of the following|"
    r"다음 중|choose|select one|true or false|yes or no)", re.I)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def iid_of(r: dict) -> str | None:
    if r.get("item_id"):
        return str(r["item_id"])
    s = r.get("id", "")
    s = re.sub(r"_[ABCPX][^_]*$", "", s)
    lang = r.get("lang", "")
    return s[len(lang) + 1:] if lang and s.startswith(lang + "_") else None


# --------------------------------------------------------------------------- #
# 1) choosing the prompts
# --------------------------------------------------------------------------- #

def load_prompts(conditions: str, flags_path: str | None, per_lang: int,
                 seed: int, args_min_ref: float = 25) -> list[dict]:
    """From the same items as the judging experiment, keep those suitable for measuring
    generation."""
    excluded = set()
    if flags_path and os.path.exists(flags_path):
        try:
            d = json.load(open(flags_path))
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, dict) and (v.get("excluded") or v.get("codey")
                                                or v.get("has_code")):
                        excluded.add(k)
            print(f"[flags] marked excluded: {len(excluded)}")
        except Exception as e:  # noqa: BLE001
            print(f"[flags] could not be read ({e})")

    by = defaultdict(dict)
    drop = Counter()
    for line in open(conditions):
        r = json.loads(line)
        if r.get("condition") != "A":
            continue
        iid = iid_of(r)
        if iid is None:
            continue
        p = r.get("prompt", "")
        ref = r.get("side_target", "")
        if (CODEY.search(ref) or FENCE.search(ref) or LATEX.search(ref)
                or f"{r['lang']}|{iid}|A" in excluded or iid in excluded):
            drop["code_or_flagged"] += 1
            continue
        if ASK_LIST.search(p):
            drop["asks_list"] += 1
            continue
        if word_equiv(p, r["lang"]) < 5:
            drop["prompt_too_short"] += 1
            continue
        if word_equiv(ref, r["lang"]) < args_min_ref:
            drop["ref_too_short"] += 1
            continue
        by[r["lang"]][iid] = {"lang": r["lang"], "item_id": iid,
                              "subset": r.get("subset", "unknown"), "prompt": p}

    rng = random.Random(seed)
    out = []
    for lang in sorted(by):
        rows = list(by[lang].values())
        rng.shuffle(rows)
        out.extend(rows[:per_lang] if per_lang else rows)
    n_drop = sum(drop.values())
    kept_total = sum(len(v) for v in by.values())
    print(f"[prompts] {len(out)} kept, {len(by)} languages, excluded {dict(drop)}")
    if n_drop and n_drop / (n_drop + kept_total) > 0.6:
        print(f"  [warning] exclusion rate is "
              f"{n_drop/(n_drop+kept_total)*100:.0f}%. Consider lowering "
              f"--min-ref-words.")
    per = Counter(r["lang"] for r in out)
    low = [l for l, n in per.items() if n < 20]
    if low:
        print(f"  [warning] fewer than 20 prompts in: {low} - safer to leave these "
              f"languages out of the aggregate")
    return out


# --------------------------------------------------------------------------- #
# 2) generation
# --------------------------------------------------------------------------- #

def do_generate(args) -> None:
    from vllm import LLM, SamplingParams

    rows = load_prompts(args.conditions, args.flags, args.per_lang, args.seed,
                        args.min_ref_words)
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()

    def render(text: str) -> str:
        msgs = [{"role": "user", "content": text}]
        try:
            out = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True,
                                          enable_thinking=False)
        except TypeError:
            out = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True)
        return out + "<think>\n</think>\n\n" if args.no_think else out

    texts = [render(r["prompt"]) for r in rows]
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature,
                        top_p=args.top_p)
    print(f"[gen] generating {len(texts)}  T={args.temperature} p={args.top_p} "
          f"max_tokens={args.max_tokens}")
    outs = llm.generate(texts, sp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r, o in zip(rows, outs):
            txt = o.outputs[0].text
            if "</think>" in txt:
                txt = txt.split("</think>")[-1]
            f.write(json.dumps({**r, "alias": args.alias, "response": txt.strip(),
                                "finish": o.outputs[0].finish_reason,
                                "gen": {"T": args.temperature, "top_p": args.top_p,
                                        "max_tokens": args.max_tokens}},
                               ensure_ascii=False) + "\n")
    print(f"-> {args.out}")


# --------------------------------------------------------------------------- #
# 3) language identification and aggregation
# --------------------------------------------------------------------------- #

def load_lid(path: str | None):
    """A GlotLID or fastText model. Falls back to a script-based identifier."""
    if path and os.path.exists(path):
        try:
            import fasttext
            m = fasttext.load_model(path)
            print(f"[lid] loaded fastText/GlotLID: {path}")

            def predict(text: str) -> str:
                lab = m.predict(text.replace("\n", " "), k=1)[0][0]
                return lab.replace("__label__", "")
            return predict, True
        except Exception as e:  # noqa: BLE001
            print(f"[lid] load failed ({e}) - using the script-based fallback")
    print("[lid] using the script-based fallback (trustworthy only for non-Latin "
          "languages)")

    def predict(text: str) -> str:
        return "__fallback__"
    return predict, False


def script_of(ch: str) -> str:
    try:
        n = unicodedata.name(ch)
    except ValueError:
        return "other"
    for s in ("HANGUL", "CJK", "HIRAGANA", "KATAKANA", "ARABIC", "CYRILLIC",
              "HEBREW", "DEVANAGARI", "GREEK", "THAI", "LATIN"):
        if s in n:
            return s
    return "other"


EXPECTED_SCRIPT = {"ko": "HANGUL", "zh": "CJK", "zho_Hant": "CJK",
                   "ja": {"CJK", "HIRAGANA", "KATAKANA"}, "ar": "ARABIC",
                   "fa": "ARABIC", "ru": "CYRILLIC", "uk": "CYRILLIC",
                   "he": "HEBREW", "hi": "DEVANAGARI", "el": "GREEK"}

# Matched to the labels GlotLID actually emits. Verified: fa -> fas_Arab,
# zh -> cmn_Hani, zho_Hant -> cmn_Hani (it does not separate Simplified from
# Traditional), ar -> arb_Arab (and ary_Arab). STRICT accepts only the language's standard
# code; LENIENT also accepts close varieties within the macrolanguage. Variety labels are
# usually identifier noise, so both are reported.
GLOT_STRICT = {"ko": {"kor"}, "zh": {"cmn"}, "zho_Hant": {"cmn"}, "ja": {"jpn"},
               "ar": {"arb"}, "fa": {"fas"}, "ru": {"rus"}, "uk": {"ukr"},
               "he": {"heb"}, "hi": {"hin"}, "el": {"ell"}, "es": {"spa"},
               "fr": {"fra"}, "de": {"deu"}, "it": {"ita"}, "pt": {"por"},
               "nl": {"nld"}, "pl": {"pol"}, "cs": {"ces"}, "ro": {"ron"},
               "tr": {"tur"}, "vi": {"vie"}, "id": {"ind"}}
GLOT_EXTRA = {"ar": {"ary", "arz", "acm", "apc", "ajp", "aeb", "ars", "apd", "ayp"},
              "fa": {"pes", "prs"}, "zh": {"zho", "yue", "lzh"},
              "zho_Hant": {"zho", "yue", "lzh"}, "id": {"msa", "zsm", "min"},
              "de": {"gsw", "bar", "nds"}, "hi": {"hin", "urd", "bho"},
              "ro": {"mol"}, "cs": {"slk"}, "uk": {"rus"} if False else set()}


def lid_base(code: str) -> str:
    return code.split("_")[0][:3].lower()


def line_in_language(line: str, lang: str, predict, has_lid: bool,
                     lenient: bool = True) -> bool | None:
    """Is this line in the target language? None when it cannot be decided."""
    if word_equiv(line, lang) < MIN_WORDS_PER_LINE:
        return None
    if has_lid:
        want = GLOT_STRICT.get(lang)
        if not want:
            return None
        if lenient:
            want = want | GLOT_EXTRA.get(lang, set())
        return lid_base(predict(line)) in want
    exp = EXPECTED_SCRIPT.get(lang)
    if exp is None:
        return None
    letters = [c for c in line if unicodedata.category(c).startswith("L")]
    if not letters:
        return None
    exps = exp if isinstance(exp, set) else {exp}
    hit = sum(1 for c in letters if script_of(c) in exps)
    return (hit / len(letters)) >= 0.5


ENGLISH_WORD = re.compile(r"^[a-z][a-z'\-]{3,}$")


def has_english_word(text: str, lang: str) -> bool:
    """Are English words mixed into a non-Latin-language response? An approximation of
    their WPR.

    They use a dictionary to exclude proper nouns and abbreviations. We approximate the
    same intent by counting only lower-case Latin words of four characters or more.
    """
    if lang not in NONLATIN:
        return False
    for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", text):
        if ENGLISH_WORD.match(w):
            return True
    return False


def do_score(args) -> None:
    predict, has_lid = load_lid(args.lid)
    rows = [json.loads(l) for l in open(args.gen)]
    alias = rows[0]["alias"] if rows else "unknown"
    per = defaultdict(lambda: {"lpr_k": 0, "lpr_n": 0, "wpr_k": 0, "wpr_n": 0,
                               "skipped": 0, "strict_k": 0})
    for r in rows:
        lang, txt = r["lang"], r["response"]
        lines = [l for l in txt.split("\n") if l.strip()]
        verdicts = [line_in_language(l, lang, predict, has_lid) for l in lines]
        usable = [v for v in verdicts if v is not None]
        d = per[lang]
        if not usable:
            d["skipped"] += 1
            continue
        ok_lines = all(usable)
        d["lpr_n"] += 1
        d["lpr_k"] += int(ok_lines)
        st = [line_in_language(l, lang, predict, has_lid, lenient=False)
              for l in lines]
        st = [v for v in st if v is not None]
        d["strict_k"] += int(bool(st) and all(st))
        if ok_lines and lang in NONLATIN:
            d["wpr_n"] += 1
            d["wpr_k"] += int(not has_english_word(txt, lang))

    print(f"\n[{alias}] generation-side language compliance (LID: "
          f"{'GlotLID/fastText' if has_lid else 'script-based fallback'})")
    print(f"  {'language':10} {'LPR':>8} {'95% CI':>16} {'strict':>7} {'n':>5} "
          f"{'WPR':>8} {'n':>5} {'undec':>7}")
    out = {"alias": alias, "has_lid": has_lid, "by_lang": {}}
    tot = [0, 0]
    tot_strict = 0
    for lang in sorted(per, key=lambda l: per[l]["lpr_k"] / max(per[l]["lpr_n"], 1)):
        d = per[lang]
        p, lo, hi = wilson(d["lpr_k"], d["lpr_n"])
        st = d["strict_k"] / d["lpr_n"] if d["lpr_n"] else float("nan")
        wp, _, _ = wilson(d["wpr_k"], d["wpr_n"]) if d["wpr_n"] else (float("nan"),) * 3
        print(f"  {lang:10} {p:8.3f} [{lo:.3f},{hi:.3f}] {st:7.3f} {d['lpr_n']:5d} "
              f"{wp:8.3f} {d['wpr_n']:5d} {d['skipped']:7d}")
        out["by_lang"][lang] = {"LPR": p, "LPR_ci": [lo, hi], "LPR_strict": st,
                                "n": d["lpr_n"], "WPR": wp if d["wpr_n"] else None,
                                "wpr_n": d["wpr_n"], "skipped": d["skipped"]}
        tot[0] += d["lpr_k"]
        tot[1] += d["lpr_n"]
        tot_strict += d["strict_k"]
    p, lo, hi = wilson(*tot)
    out["LPR_overall"] = {"rate": p, "ci": [lo, hi], "n": tot[1],
                          "strict": tot_strict / tot[1] if tot[1] else float("nan")}
    print(f"  {'all':10} {p:8.3f} [{lo:.3f},{hi:.3f}] "
          f"{out['LPR_overall']['strict']:7.3f} {tot[1]:5d}")
    if not has_lid:
        print("\n  [note] the fallback identifier is trustworthy only for non-Latin "
              "languages.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\n-> {args.out}")


# --------------------------------------------------------------------------- #
# 4) contrast with the judging side
# --------------------------------------------------------------------------- #

def do_compare(args) -> None:
    files = sorted(glob.glob(args.scored))
    if not files:
        raise SystemExit(f"no scored files found: {args.scored}")
    JA = json.load(open(args.judge_a)) if args.judge_a else {}

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r

    def sp(a, b):
        ra, rb = ranks(a), ranks(b)
        n = len(a)
        ma, mb = sum(ra) / n, sum(rb) / n
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
        return num / den if den else float("nan")

    print(f"{'='*78}\nWithin one model: generation-side compliance against "
          f"judging-side selection\n{'='*78}")
    print(f"  {'judge':22}{'gen LPR':>10}{'gen fail':>10}{'judge A':>9}{'ratio':>8}")
    rows = []
    for f in files:
        d = json.load(open(f))
        al = d["alias"]
        lpr = d["LPR_overall"]["rate"]
        A = (JA.get(al) or {}).get("ALL")
        fail = 1 - lpr
        ratio = (fail / A) if (A and A > 0) else float("nan")
        print(f"  {al:22}{lpr:>10.3f}{fail:>10.4f}"
              f"{A if A is not None else float('nan'):>9.4f}{ratio:>8.1f}")
        rows.append({"alias": al, "LPR": lpr, "gen_fail": fail, "A": A,
                     "by_lang": d["by_lang"]})

    ok = [r for r in rows if r["A"]]
    if ok:
        gf = [r["gen_fail"] for r in ok]
        aa = [r["A"] for r in ok]
        print(f"\n  generation failure rate {min(gf):.4f} ~ {max(gf):.4f}")
        print(f"  judging A               {min(aa):.4f} ~ {max(aa):.4f}")

    cors = []
    if JA:
        print(f"\n  within-judge rank correlation over languages "
              f"(generation failure against judging A)")
        for r in rows:
            jl = JA.get(r["alias"], {})
            common = sorted(l for l in set(r["by_lang"]) & set(jl)
                            if l != "ALL" and r["by_lang"][l]["n"] >= 20)
            if len(common) < 8:
                print(f"    {r['alias']:22} only {len(common)} shared languages - "
                      f"skipped")
                continue
            x = [1 - r["by_lang"][l]["LPR"] for l in common]
            y = [jl[l] for l in common]
            c = sp(x, y)
            if c == c:
                print(f"    {r['alias']:22} {len(common):2d} languages  "
                      f"Spearman {c:+.3f}")
                cors.append(c)
        if cors:
            print(f"    mean {sum(cors)/len(cors):+.3f}  "
                  f"positive in {sum(1 for c in cors if c > 0)/len(cors):.0%}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"judges": rows, "within_judge_spearman": cors},
              open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\n-> {args.out}")


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--alias", required=True)
    g.add_argument("--conditions", required=True)
    g.add_argument("--flags", default=None)
    g.add_argument("--per-lang", type=int, default=50)
    g.add_argument("--min-ref-words", type=float, default=25)
    g.add_argument("--max-tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.3)
    g.add_argument("--top-p", type=float, default=0.75)
    g.add_argument("--max-model-len", type=int, default=4096)
    g.add_argument("--tp", type=int, default=1)
    g.add_argument("--no-think", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True)

    s = sub.add_parser("score")
    s.add_argument("--gen", required=True)
    s.add_argument("--lid", default=None, help="path to a GlotLID model.bin")
    s.add_argument("--out", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--scored", required=True, help="glob")
    c.add_argument("--judge-a", default=None,
                   help='JSON of the form {"alias": {"lang": A_value, "ALL": overall}}')
    c.add_argument("--out", required=True)

    args = ap.parse_args()
    {"generate": do_generate, "score": do_score, "compare": do_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
