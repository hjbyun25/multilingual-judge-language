"""LLMBar forward translation -- translate the English source into
ko/ja/de/ar and treat that as the 'original'.

Decisions:
  - chosen = output_{label}, rejected = the other one
  - the sentence-count rule (2.3) is applied to the English source first,
    cutting it down to 231 pairs, and only then is it translated
  - the translation path uses build_sentence_cache.translate_pass as it is.
    Only the prompt is swapped for TRANSLATE_BACK (English -> target
    language).

Usage:
    python3 llmbar_forward.py --translator /path/to/Qwen2.5-32B-Instruct \
        --langs ko ja de ar --out runs/native/llmbar/translated.jsonl --tp 2
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

# Find the directory holding the shared modules (gen_conditions, audit,
# flagutil, mcpair ...). In the working copy that is the same directory as
# this file; in the public copy it is one level up. The same code has to run
# in both layouts so the two copies do not diverge.
_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent):
    if (_d / "gen_conditions.py").exists():
        sys.path.insert(0, str(_d))
        break
else:
    raise SystemExit("[abort] Could not find the directory holding "
                     "gen_conditions.py. Run this from the directory with "
                     "the shared modules, or below it.")
sys.path.insert(0, str(_HERE))
from build_sentence_cache import split_sents, translate_pass   # noqa: E402
from gen_conditions import TRANSLATE_BACK, LANG_NAMES          # noqa: E402
from native_eligible import OUTLANG_RE                         # noqa: E402

SIDES = ("prompt", "chosen", "rejected")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", required=True)
    ap.add_argument("--raw", default="runs/native/llmbar_raw.json")
    ap.add_argument("--langs", nargs="+", default=["ko", "ja", "de", "ar"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()

    raw = json.load(open(a.raw, encoding="utf-8"))
    drop = collections.Counter()
    src = []
    for i, r in enumerate(raw):
        lab = int(r["label"])
        if lab not in (1, 2):
            drop["label is neither 1 nor 2"] += 1
            continue
        chosen = r[f"output_{lab}"]
        rejected = r[f"output_{3 - lab}"]
        # 2.2 output-language instruction -- applied to the English instruction
        if any(p.search(r["input"]) for p in OUTLANG_RE):
            drop["R2 output-language instruction"] += 1
            continue
        # 2.3 sentence count -- applied to the English source first (8.4)
        if len(split_sents(chosen)) < 2 or len(split_sents(rejected)) < 2:
            drop["R3 sentence count (English source)"] += 1
            continue
        src.append({"pid": f"llmbar_{i:04d}", "subset_src": r["_subset"],
                    "prompt": r["input"], "chosen": chosen, "rejected": rejected,
                    "label": lab})
    print(f"[llmbar] source {len(raw)} pairs -> {len(src)} pairs to translate")
    for why, n in sorted(drop.items(), key=lambda x: -x[1]):
        print(f"  dropped {n}: {why}")
    if not src:
        raise SystemExit("[abort] 0 pairs to translate.")
    missing = [l for l in a.langs if l not in LANG_NAMES]
    if missing:
        raise SystemExit(f"[abort] languages not in LANG_NAMES: {missing}")

    sents_of, need = {}, {}
    for lang in a.langs:
        for r in src:
            for side in SIDES:
                ks = ((lang, r["pid"]), side)
                sents_of[ks] = split_sents(r[side])
                if not sents_of[ks]:
                    raise SystemExit(f"[abort] sentence split came back "
                                     f"empty: {r['pid']} {side}")
                need[ks] = list(range(len(sents_of[ks])))
    total = sum(len(v) for v in sents_of.values())
    print(f"[llmbar] {len(a.langs)} languages x {len(src)} pairs x 3 texts = "
          f"{len(sents_of)} texts, {total} sentences")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.translator, tensor_parallel_size=a.tp, dtype="bfloat16",
              trust_remote_code=True, max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1024, temperature=0.0)

    def prompt_of(ks, numbered):
        lang = ks[0][0]
        return TRANSLATE_BACK.format(name=LANG_NAMES[lang], numbered=numbered)

    got, log, samples = collections.defaultdict(dict), [], []
    for stage, chunk in (("stage 1", a.chunk), ("stage 2", 4), ("stage 3", 1)):
        if not need:
            break
        # At stage 3 (one sentence) the whole output is taken even when the
        # number parsing fails. That is the case where a numbered list inside
        # the source collides with the translator's output numbering.
        filled, extra = translate_pass(llm, tok, sp, need, sents_of, chunk,
                                       stage, log, raw_single=(chunk == 1), prompt_of=prompt_of)
        for ks, d in filled.items():
            got[ks].update(d)
        samples.extend(extra.get("samples", []))
        need = {ks: [j for j in idxs if j not in got[ks]]
                for ks, idxs in need.items()}
        need = {ks: idxs for ks, idxs in need.items() if idxs}

    by = collections.defaultdict(dict)
    lost = set()
    for ks, sents in sents_of.items():
        d = got.get(ks, {})
        if len(d) != len(sents):
            lost.add(ks[0])
            continue
        by[ks[0]][ks[1]] = " ".join(d[j] for j in range(len(sents)))

    meta = {r["pid"]: r for r in src}
    n_rows = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for key in sorted(by):
            if key in lost or len(by[key]) != 3:
                continue
            lang, pid = key
            m = meta[pid]
            f.write(json.dumps({
                "dataset": "llmbar", "lang": lang, "pid": f"{pid}_{lang}",
                "item": m["prompt"],            # cluster = English instruction
                "prompt": by[key]["prompt"],
                "chosen": by[key]["chosen"],
                "rejected": by[key]["rejected"],
                "meta": {"subset_src": m["subset_src"], "label": m["label"],
                         "src_prompt_en": m["prompt"]},
            }, ensure_ascii=False) + "\n")
            n_rows += 1

    want = len(a.langs) * len(src)
    pair_loss = (want - n_rows) / want
    # Checked per language too. Looking only at the overall total hides a
    # large loss in one language.
    wrote = collections.Counter(k[0] for k in by if k not in lost and len(by[k]) == 3)
    per_lang = {l: round((len(src) - wrote[l]) / len(src), 4) for l in a.langs}
    worst = max(per_lang.items(), key=lambda x: x[1])
    rep = {"pairs_source": len(src), "langs": a.langs,
           "pairs_expected": want, "pairs_written": n_rows,
           "pair_loss_share": round(pair_loss, 4),
           "sentences_total": total,
           "sentences_first_stage": log[0]["sentences_filled"] if log else 0,
           "pair_loss_by_lang": per_lang,
           "pairs_written_by_lang": dict(wrote),
           "stages": log, "dropped_before_translation": dict(drop)}
    json.dump(rep, open(str(a.out) + ".report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if samples:
        json.dump(samples, open(str(a.out) + ".failures.json", "w",
                                encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[llmbar] saved {n_rows}/{want} pairs, pair loss {pair_loss:.2%}")
    if n_rows == 0:
        raise SystemExit("[abort] 0 pairs saved.")
    print("[llmbar] pair loss by language: "
          + ", ".join(f"{l} {v:.2%}" for l, v in per_lang.items()))
    if pair_loss > 0.02:
        raise SystemExit(f"[abort] overall pair loss {pair_loss:.1%} > 2%. "
                         f"See {a.out}.failures.json.")
    if worst[1] > 0.02:
        raise SystemExit(f"[abort] language {worst[0]} pair loss "
                         f"{worst[1]:.1%} > 2%. Overall passes at "
                         f"{pair_loss:.1%}, but a large loss hidden in one "
                         f"language creates a selection bias in that language.")
    print(f"[llmbar] pair loss overall {pair_loss:.2%}, worst language "
          f"{worst[0]} {worst[1]:.2%} -- 2% gate passed overall and per language")


if __name__ == "__main__":
    main()
