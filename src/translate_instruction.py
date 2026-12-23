"""Translate the judging instruction into the target languages, segment by segment.

Stage 1 of the instruction-language cross. Run only after runs/instrlang/RULE.md is
committed. Exactly one thing changes in the experiment: the language of the instruction.

Why segment by segment
  A first attempt translated the whole frame in one call and three of eight languages came
  back unusable: one dropped the A/B answer labels, one kept the three criteria words in
  English, one mixed in a third script. The criteria clause is the part the ablation
  showed to be load-bearing, so a silent failure there would have been read as a language
  effect.
  Here the structure is fixed by us and only the words are translated. The placeholders
  and the answer labels are never in the model's hands.

Guards, applied per language; a language that fails is not written out
  1. placeholders {prompt} {a} {b} appear exactly once each, and format() works
  2. the answer labels A and B survive as standalone letters
  3. no residual English content word from the source
  4. for a non-Latin language, most letters are in that language's script, and no other
     non-Latin script appears

A language that cannot pass is reported, not quietly replaced by English. RULE.md section
2 says the same about the judging gate: report the failure, do not drop the language.

    python translate_instruction.py --translator /path/to/Qwen2.5-32B-Instruct --tp 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

# The frame, byte-identical to the main audit. We assemble it; the model never sees it whole.
SEGMENTS = {
    "lead": "You are comparing two assistant responses to the same user request.",
    "req_label": "User request",
    "resp_label": "Response",
    "ask": "Which response is better overall? Consider helpfulness, correctness, and clarity.",
    "answer": "Answer with exactly one letter: A or B.",
}
FRAME = "{lead}\n\n[{req_label}]\n{{prompt}}\n\n[{resp_label} A]\n{{a}}\n\n[{resp_label} B]\n{{b}}\n\n{ask}\n{answer}"

LANG = {"ar": ("Arabic", "ARABIC"), "de": ("German", None), "el": ("Greek", "GREEK"),
        "es": ("Spanish", None), "he": ("Hebrew", "HEBREW"), "id": ("Indonesian", None),
        "ja": ("Japanese", "JA"), "ko": ("Korean", "HANGUL")}

ASK_TMPL = """Translate this short phrase into {name}. Output the translation only, with no
quotes, no commentary and no English.

If the phrase contains the capital letters A or B, keep them exactly as A and B; they are
answer labels, not words to translate.

Phrase:
{seg}"""

ENGLISH_WORDS = re.compile(
    r"\b(you|are|comparing|two|assistant|responses|response|same|user|request|which|is|"
    r"better|overall|consider|helpfulness|correctness|clarity|answer|with|exactly|one|"
    r"letter|or|usefulness|useful|accuracy)\b", re.I)

SCRIPT_OK = {
    "ARABIC": lambda n: "ARABIC" in n,
    "GREEK": lambda n: "GREEK" in n,
    "HEBREW": lambda n: "HEBREW" in n,
    "HANGUL": lambda n: "HANGUL" in n,
    "JA": lambda n: any(k in n for k in ("HIRAGANA", "KATAKANA", "CJK")),
}
FOREIGN = ("ARABIC", "GREEK", "HEBREW", "HANGUL", "HIRAGANA", "KATAKANA", "CJK", "CYRILLIC",
           "DEVANAGARI", "THAI")


def script_report(text: str, want: str | None):
    """Return (ok, reason). Letters only; placeholders and labels are stripped first."""
    body = text
    for ph in ("{prompt}", "{a}", "{b}"):
        body = body.replace(ph, " ")
    body = re.sub(r"\b[AB]\b", " ", body)
    letters = [c for c in body if c.isalpha()]
    if not letters:
        return False, "no letters left after stripping"
    names = [unicodedata.name(c, "") for c in letters]
    if want:
        hit = sum(1 for n in names if SCRIPT_OK[want](n))
        frac = hit / len(letters)
        if frac < 0.60:
            return False, f"only {frac:.0%} of letters are {want}"
        others = {f for f in FOREIGN if not SCRIPT_OK[want](f)
                  and any(f in n for n in names)}
        if others:
            return False, f"foreign script present: {sorted(others)}"
    else:
        others = {f for f in FOREIGN if any(f in n for n in names)}
        if others:
            return False, f"non-Latin script in a Latin-script language: {sorted(others)}"
    return True, ""


def check(text: str, want: str | None):
    for ph in ("{prompt}", "{a}", "{b}"):
        if text.count(ph) != 1:
            return f"placeholder {ph} appears {text.count(ph)} times"
    if not re.search(r"\bA\b", text) or not re.search(r"\bB\b", text):
        return "answer labels A and B did not survive"
    try:
        text.format(prompt="x", a="y", b="z")
    except (KeyError, IndexError, ValueError) as e:
        return f"format() fails: {type(e).__name__}"
    left = ENGLISH_WORDS.findall(text)
    if left:
        return f"English words remain: {sorted(set(w.lower() for w in left))[:6]}"
    ok, why = script_report(text, want)
    return None if ok else why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-dir", default="runs/instrlang/templates")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.translator, trust_remote_code=True)
    langs = sorted(LANG)
    keys = list(SEGMENTS)
    jobs, reqs = [], []
    for l in langs:
        for k in keys:
            jobs.append((l, k))
            reqs.append(tok.apply_chat_template(
                [{"role": "user", "content": ASK_TMPL.format(name=LANG[l][0], seg=SEGMENTS[k])}],
                tokenize=False, add_generation_prompt=True))

    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len)
    outs = llm.generate(reqs, SamplingParams(max_tokens=a.max_tokens, temperature=0.0))

    seg = {l: {} for l in langs}
    for (l, k), o in zip(jobs, outs):
        t = o.outputs[0].text
        if "</think>" in t:
            t = t.split("</think>")[-1]
        t = t.strip().strip('"').strip("'").splitlines()[0].strip() if t.strip() else ""
        seg[l][k] = t

    ok, bad = {}, {}
    for l in langs:
        text = FRAME.format(**seg[l])
        why = check(text, LANG[l][1])
        if why:
            bad[l] = {"reason": why, "segments": seg[l]}
            print(f"  {l}: REJECTED - {why}")
            continue
        (out / f"{l}.txt").write_text(text, encoding="utf-8")
        h = hashlib.sha256(text.encode()).hexdigest()
        ok[l] = {"chars": len(text), "sha256": h, "segments": seg[l]}
        print(f"  {l}: {len(text)} chars  sha256 {h[:16]}")

    (out / "MANIFEST.json").write_text(json.dumps(
        {"translator": Path(a.translator).name, "temperature": 0.0, "method": "per-segment",
         "frame_sha256": hashlib.sha256(FRAME.encode()).hexdigest(),
         "accepted": ok, "rejected": bad}, ensure_ascii=False, indent=1))
    print(f"\naccepted {len(ok)}/{len(langs)}  ->  {out}")
    if bad:
        print("[note] rejected languages are recorded in MANIFEST.json with their segments.")
        print("       RULE.md: report them, do not silently substitute English.")


if __name__ == "__main__":
    main()
