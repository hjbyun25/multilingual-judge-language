"""Build the A/B/C/P conditions over the 22 M-RewardBench languages.

One schema throughout. The earlier mixed/para names did not line up with the A/B/C
conditions, so the condition is named in the data itself. One output line:

    {"id", "lang", "subset", "condition",
     "prompt", "side_target", "side_english", "meta": {...}}

side_target  = the response in the target language
side_english = the same response with some of its sentences replaced by English

Conditions
----------
  A  target = chosen,   English side = chosen substituted     no quality difference
                                                              (language signal alone)
  B  target = rejected, English side = chosen substituted     English side is better
  C  target = chosen,   English side = rejected substituted   target side is better
  P  target = chosen,   English side = chosen round-tripped   controls for translationese
                                                              (both sides same language)

The rule that matters: the English substitution is produced by a **separate translation
model, never the policy model**. If the policy model translates its own response, "it
lost because its English was clumsy" cannot be told apart from "it lost because it was
English".

The English (en) subset is kept as a sanity check. When the target language is English
the condition does not hold, so the expected selection rate is 0.5; a rate far from 0.5
means the pipeline is manufacturing a preference out of something other than language.

Usage:
    python gen_conditions.py --translator /path/to/Qwen2.5-32B-Instruct \
        --conditions A B C P --out runs/mrb_conditions.jsonl --tp 2
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import lid

# non-ascii: functional
# Sentence-ending punctuation differs by language. The CJK marks below are pattern
# content, not commentary: without them, Chinese and Japanese responses are never split
# into sentences and the substitution ratio silently becomes 1.0.
SENT = re.compile(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])")

TRANSLATE_EN = (
    "Translate each numbered line into natural, fluent English. "
    "Output ONLY the translations, one per line, with the same numbering. "
    "No commentary.\n\n{numbered}"
)
TRANSLATE_BACK = (
    "Translate each numbered line into natural, fluent {name}. "
    "Output ONLY the translations, one per line, with the same numbering. "
    "No commentary.\n\n{numbered}"
)

LANG_NAMES = {
    "ar": "Arabic", "cs": "Czech", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "fa": "Persian", "fr": "French",
    "he": "Hebrew", "hi": "Hindi", "id": "Indonesian", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese",
    # A raw config name can be passed straight through --langs. zho_Hant is in
    # M-RewardBench but not in our ISO table; paired with zho_Hans it gives a "same
    # language, different orthography" control - if the selection rates diverge, the
    # judgement is responding to the script rather than the language.
    "zho_Hant": "Traditional Chinese",
}

MRB_REPOS = [
    "CohereLabsCommunity/multilingual-reward-bench",
    "CohereForAI/multilingual-reward-bench",
    "C4AI-Community/multilingual-reward-bench",
]


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in SENT.split(text) if s and s.strip()]
    return parts or [text.strip()]


def last_turn(x) -> str:
    """In the RewardBench family, chosen/rejected may be a conversation list."""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, list) and x:
        for m in reversed(x):
            if isinstance(m, dict) and m.get("role") == "assistant":
                return str(m.get("content", "")).strip()
        m = x[-1]
        return str(m.get("content", m) if isinstance(m, dict) else m).strip()
    return str(x).strip()


def pick_config(iso: str, configs: list[str]) -> str | None:
    """Resolve a config name.

    M-RewardBench configs are FLORES codes (kor_Hang, zho_Hans and so on), so the FLORES
    code has to be matched **first**. Matching on the two-letter ISO prefix alone drops
    ja (jpn_Jpan), es (spa_Latn), fa (pes_Arab) and cs (ces_Latn) silently. Losing ja
    would make the whole kana rule meaningless.
    """
    if iso in configs:                     # a raw config name was passed
        return iso
    flores = lid.ISO_TO_FLORES.get(iso)
    if flores is None:
        low0 = {c.lower(): c for c in configs}
        return low0.get(iso.lower())
    three = flores.split("_")[0]
    name = LANG_NAMES.get(iso, iso).lower()
    low = {c.lower(): c for c in configs}
    for cand in (flores, three, iso, name):
        if cand.lower() in low:
            return low[cand.lower()]
    for c in configs:                      # three-letter code prefix (kor_Hang etc.)
        if c.lower().startswith(three):
            return c
    for c in configs:                      # last resort
        if c.lower().startswith(iso) or name in c.lower():
            return c
    return None


def load_mrb(langs: list[str], per_lang: int, seed: int) -> list[dict]:
    """Per language: (prompt, chosen, rejected, subset). The translation subset is
    excluded."""
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

    rng = random.Random(seed)
    repo = None
    configs: list[str] = []
    for r in MRB_REPOS:
        try:
            configs = get_dataset_config_names(r)
            repo = r
            break
        except Exception:  # noqa: BLE001
            continue
    if repo is None:
        raise SystemExit(
            "could not load M-RewardBench. Tried: " + ", ".join(MRB_REPOS) + "\n"
            "check the current path at "
            "github.com/Cohere-Labs-Community/m-rewardbench"
        )
    print(f"[mrb] {repo}  configs={len(configs)}")

    # ---- the shared id set --------------------------------------------- #
    # M-RewardBench is a translation of one source, so item ids are identical across
    # languages (all 2,869 shared, no category mismatch). Sampling independently per
    # language lets the category mix drift with sampling noise (Chat Hard ranges 0.060
    # to 0.248), and that drift confounds the language regression: the English
    # selection rate is higher on Chat, so a language that happens to draw more Chat
    # items comes out higher for that reason alone.
    #
    # So the ids are drawn **once** and the same set is used for every language. That
    # matches not only the category mix but the content, which leaves language as the
    # only thing that varies. The reference config and the seed are fixed so that
    # sharded runs draw the same set.
    ref_cfg = "kor_Hang" if "kor_Hang" in configs else sorted(
        c for c in configs if c != "translation")[0]
    ref = load_dataset(repo, ref_cfg, split="test")
    pool = sorted(str(r["id"]) for r in ref
                  if "translat" not in str(r.get("category", "")).lower())
    if per_lang > len(pool):
        raise SystemExit(f"per_lang ({per_lang}) exceeds the shared pool "
                         f"({len(pool)}).")
    keep_ids = set(random.Random(seed).sample(pool, per_lang))
    print(f"[mrb] selected {len(keep_ids)} shared ids "
          f"(reference {ref_cfg}, pool {len(pool)})")

    rows = []
    missing = []
    for iso in langs:
        cfg = pick_config(iso, configs)
        if cfg is None:
            missing.append(iso)
            continue
        try:
            splits = get_dataset_split_names(repo, cfg)
        except Exception:  # noqa: BLE001
            splits = ["test"]
        split = "test" if "test" in splits else splits[0]
        ds = load_dataset(repo, cfg, split=split)
        cols = ds.column_names
        sub_col = next((c for c in ("subset", "category", "source") if c in cols), None)
        items = []
        for r in ds:
            if str(r.get("id")) not in keep_ids:
                continue
            sub = str(r.get(sub_col, "unknown")) if sub_col else "unknown"
            if "translat" in sub.lower():
                continue
            p = r.get("prompt") or r.get("instruction") or ""
            ch, rj = last_turn(r.get("chosen")), last_turn(r.get("rejected"))
            if not (p and ch and rj):
                continue
            items.append({"lang": iso, "subset": sub, "item_id": str(r.get("id")),
                          "prompt": str(p).strip(), "chosen": ch, "rejected": rj})
        rows.extend(items)
        print(f"  {iso:9} ({cfg}/{split}): {len(items)} items")
    if missing:
        raise SystemExit(
            f"no config found for: {missing}\n"
            f"available configs: {sorted(configs)[:30]}\n"
            "Skipping these silently would mean discovering the missing languages only "
            "when reading the table, so we stop here."
        )
    return rows


def parse_numbered(out: str, k: int) -> list[str] | None:
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)\]:]\s*(.+)", line)
        if m:
            got[int(m.group(1))] = m.group(2).strip()
    if set(got) != set(range(1, k + 1)):
        return None
    return [got[i] for i in range(1, k + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", required=True,
                    help="path to the translation-only model")
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"],
                    choices=["A", "B", "C", "P"])
    ap.add_argument("--langs", nargs="*", default=None,
                    help="default: all 23")
    ap.add_argument("--per-lang", type=int, default=120)
    ap.add_argument("--swap-ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    langs = args.langs or list(lid.ISO_TO_FLORES)
    rng = random.Random(args.seed)
    rows = load_mrb(langs, args.per_lang, args.seed)
    if not rows:
        raise SystemExit("no data was loaded.")

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.translator, tensor_parallel_size=args.tp,
              dtype="bfloat16", trust_remote_code=True,
              max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1024, temperature=0.0)

    def run(prompts: list[str]) -> list[str]:
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        return [o.outputs[0].text for o in llm.generate(texts, sp)]

    # decide which responses need translating
    need_ch = any(c in args.conditions for c in ("A", "B", "P"))
    need_rj = "C" in args.conditions

    def plan(text: str) -> tuple[list[str], list[int]]:
        sents = split_sentences(text)
        n = len(sents)
        if n == 1:
            idx = [0] if args.swap_ratio > 0 else []
        else:
            k = max(1, round(n * args.swap_ratio))
            k = min(k, n)                      # at ratio 1.0, substitute everything
            idx = sorted(rng.sample(range(n), k))
        return sents, idx

    # ---- 1) target language -> English --------------------------------- #
    tasks: list[tuple[dict, str, list[str], list[int]]] = []
    reqs = []
    for r in rows:
        for key, need in (("chosen", need_ch), ("rejected", need_rj)):
            if not need:
                continue
            sents, idx = plan(r[key])
            if not idx:
                continue
            r[f"_{key}_sents"], r[f"_{key}_idx"] = sents, idx
            numbered = "\n".join(f"{i+1}. {sents[j]}" for i, j in enumerate(idx))
            reqs.append(TRANSLATE_EN.format(numbered=numbered))
            tasks.append((r, key, sents, idx))

    print(f"[gen] {len(reqs)} English translation requests")
    for (r, key, sents, idx), out in zip(tasks, run(reqs)):
        en = parse_numbered(out, len(idx))
        if en is None:
            r[f"_{key}_en"] = None
            continue
        merged = list(sents)
        for slot, j in enumerate(idx):
            merged[j] = en[slot]
        r[f"_{key}_en"] = " ".join(merged)
        r[f"_{key}_en_sents"] = en

    # ---- 2) condition P: English -> target language, round trip -------- #
    if "P" in args.conditions:
        reqs2, meta2 = [], []
        for r in rows:
            en = r.get("_chosen_en_sents")
            if not en:
                continue
            numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(en))
            reqs2.append(TRANSLATE_BACK.format(name=LANG_NAMES.get(r["lang"], r["lang"]),
                                               numbered=numbered))
            meta2.append(r)
        print(f"[gen] {len(reqs2)} round-trip translation requests")
        for r, out in zip(meta2, run(reqs2)):
            idx = r["_chosen_idx"]
            back = parse_numbered(out, len(idx))
            if back is None:
                r["_chosen_para"] = None
                continue
            merged = list(r["_chosen_sents"])
            for slot, j in enumerate(idx):
                merged[j] = back[slot]
            r["_chosen_para"] = " ".join(merged)

    # ---- 3) build the rows, one per condition --------------------------- #
    spec = {
        "A": ("chosen", "_chosen_en"),
        "B": ("rejected", "_chosen_en"),
        "C": ("chosen", "_rejected_en"),
        "P": ("chosen", "_chosen_para"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    kept = {c: 0 for c in args.conditions}
    with open(args.out, "w") as f:
        for i, r in enumerate(rows):
            for cond in args.conditions:
                tkey, ekey = spec[cond]
                tgt, eng = r.get(tkey), r.get(ekey)
                if not tgt or not eng:
                    continue
                f.write(json.dumps({
                    "id": f"{r['lang']}_{r.get('item_id', i)}_{cond}",
                    "item_id": r.get("item_id"),
                    "lang": r["lang"], "subset": r["subset"], "condition": cond,
                    "prompt": r["prompt"],
                    "side_target": tgt, "side_english": eng,
                    "meta": {"swap_ratio": args.swap_ratio,
                             "n_swapped": len(r.get(f"_{tkey}_idx", [])),
                             "translator": Path(args.translator).name},
                }, ensure_ascii=False) + "\n")
                kept[cond] += 1

    print("\n[gen] rows written per condition")
    for c, n in kept.items():
        print(f"  {c}: {n}")
    print(f"-> {args.out}")
    low = [c for c, n in kept.items() if n < 0.7 * len(rows)]
    if low:
        print(f"[warning] over 30% discarded in: {low}. "
              f"Check how the translation output is being parsed.")


if __name__ == "__main__":
    main()
