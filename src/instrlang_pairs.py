"""Build the target-language-instruction arm. Judging only; no generation.

Reads the translated instructions produced by translate_instruction.py and attaches each
one to the pairs of its own language, as the `template` field that audit_tmpl.py and
api_judge.py already honour. Nothing else changes: same pairs, same ids, same order swap.

Conditions
  A  the main measure, content matched and language differing
  P  control, no language contrast for the instruction language to interact with
  S  the gate of RULE.md section 2, both responses in the target language

The English control arm is not re-run. The existing audit records already hold it for the
same pair ids, which is why this experiment costs judging on one arm only.

    python instrlang_pairs.py --out runs/instrlang/pairs.jsonl
"""
from __future__ import annotations
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path

LANGS = ["ar", "de", "el", "es", "he", "id", "ja", "ko"]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="runs/instrlang/templates")
    ap.add_argument("--conditions", default="runs/mrb_conditions.jsonl")
    ap.add_argument("--s-pairs", default="runs/debias_S_pairs.jsonl")
    ap.add_argument("--item-source", default="runs/debias_pairs.jsonl")
    ap.add_argument("--out", default="runs/instrlang/pairs.jsonl")
    a = ap.parse_args()

    tmpl = {}
    for l in LANGS:
        p = Path(a.templates) / f"{l}.txt"
        if not p.exists():
            raise SystemExit(f"[abort] missing translated instruction: {p}")
        tmpl[l] = p.read_text(encoding="utf-8")
    print(f"[templates] loaded {len(tmpl)}")

    items = {json.loads(x)["item_id"] for x in open(a.item_source)}
    print(f"[items] {len(items)} evaluation items")

    rows = []
    for x in open(a.conditions):
        r = json.loads(x)
        if r["lang"] in tmpl and r["item_id"] in items and r["condition"] in ("A", "P"):
            rows.append(r)
    for x in open(a.s_pairs):
        r = json.loads(x)
        if r["lang"] in tmpl:
            rows.append(r)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for r in rows:
            rec = dict(r)
            rec["template"] = tmpl[r["lang"]]
            rec["instr_lang"] = r["lang"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    c = Counter(r["condition"] for r in rows)
    print(f"[built] {n} pairs  conditions {dict(c)}  languages {len({r['lang'] for r in rows})}")
    print(f"judgements: {n} x 2 orders = {n * 2:,} per judge")
    print(f"-> {a.out}")

if __name__ == "__main__":
    main()
