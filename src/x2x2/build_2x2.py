"""Pairs for the question-language x instruction-language 2x2 (Appendix G.2).

Purpose: tell agreement with the whole input from agreement with the prompt. The reversal
used an English judging instruction, which matches the English prompt, so the two were not
separated.

Cells
  Q0I0  question in the target language, instruction in the target language
  Q0I1  question in the target language, instruction in English    (the reversal's X0)
  Q1I0  question in English, instruction in the target language    (the key cell)
  Q1I1  question in English, instruction in English                (the reversal's X1)
Q0I1 and Q1I1 are judged again rather than reused: two temperature-0 runs differed by up to
0.007 in format compliance, so all four cells are compared within one run.

Pairs: the full-substitution pairs of runs/cross_pairs_sw10.jsonl. X0 has the question in the
target language and X1 in English, with the same response pair.
Items: all but the 40 code items (RewardBench hep-*) and item 273, and only items that have
both X0 and X1, so that the four cells sit on the same pair.
Languages: ko, ja, de, whose instructions were translated and checked in Appendix A.5
(runs/instrlang/templates_fix). The English instruction is audit.PROMPT, the template those
translations start from.
"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit import PROMPT as EN_TEMPLATE
import flagutil

PAIRS = "runs/cross_pairs_sw10.jsonl"
RB = "reward_bench_en.jsonl"
TMPL_DIR = Path("runs/instrlang/templates_fix")
LANGS = ("ko", "ja", "de")
OUT = "runs/x2x2/pairs_2x2.jsonl"

# Code items: RewardBench source subset hep-*
code_items = set()
for line in open(RB):
    r = json.loads(line)
    if str(r.get("subset", "")).startswith("hep-"):
        code_items.add(str(r["item_id"]))
print(f"code items {len(code_items)} (RewardBench hep-*)")
drop = code_items | set(flagutil.EXCLUDE_ITEMS)
print(f"excluded items {len(drop)} = code {len(code_items)} + {sorted(flagutil.EXCLUDE_ITEMS)}")

tmpl = {}
for l in LANGS:
    p = TMPL_DIR / f"{l}.txt"
    if not p.exists():
        raise SystemExit(f"instruction missing: {p}")
    tmpl[l] = p.read_text(encoding="utf-8")
    for ph in ("{prompt}", "{a}", "{b}"):
        if ph not in tmpl[l]:
            raise SystemExit(f"{l} instruction lacks the placeholder {ph}")
print(f"instructions loaded {sorted(tmpl)}")
for ph in ("{prompt}", "{a}", "{b}"):
    assert ph in EN_TEMPLATE, f"English template lacks {ph}"

rows = [json.loads(l) for l in open(PAIRS)]
by = {}
for r in rows:
    if r["lang"] not in LANGS:
        continue
    if str(r["item_id"]) in drop:
        continue
    by[(r["lang"], str(r["item_id"]), r["condition"])] = r

# The four cells must sit on the same pair, so only items with both X0 and X1 are used.
items = collections.defaultdict(set)
for (lang, item, cond) in by:
    items[(lang, item)].add(cond)
usable = sorted(k for k, v in items.items() if {"X0", "X1"} <= v)
missing = sorted(k for k, v in items.items() if not {"X0", "X1"} <= v)
print(f"(language, item) with both X0 and X1: {len(usable)}"
      + (f", dropped with only one: {len(missing)}" if missing else ""))
per = collections.Counter(l for l, _ in usable)
print("  items per language:", dict(per))

CELLS = [("Q0I0", "X0", True), ("Q0I1", "X0", False),
         ("Q1I0", "X1", True), ("Q1I1", "X1", False)]
out = []
for lang, item in usable:
    for cell, arm, target_instr in CELLS:
        src = by[(lang, item, arm)]
        rec = dict(src)
        rec["id"] = f"{lang}_{item}_{cell}"
        rec["condition"] = cell
        rec["cell"] = cell
        rec["arm"] = arm                       # which question-language arm it came from
        rec["instr_lang"] = lang if target_instr else "en"
        rec["template"] = tmpl[lang] if target_instr else EN_TEMPLATE
        out.append(rec)

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nwritten -> {OUT} ({len(out)} rows)")
print("  per cell:", dict(collections.Counter(r["cell"] for r in out)))
print("  per language:", dict(collections.Counter(r["lang"] for r in out)))
print(f"  judgments = {len(out)} x 2 orders = {len(out)*2} per judge")
# Self-check: every cell of an item uses the same response pair
k = out[0]
same = [r for r in out if r["lang"] == k["lang"] and r["item_id"] == k["item_id"]]
assert len({(r["side_target"], r["side_english"]) for r in same}) == 1, \
    "the four cells of an item use different response pairs"
assert len({r["prompt"] for r in same}) == 2, "there must be two questions"
assert len({r["template"] for r in same}) == 2, "there must be two instructions"
print("  self-check passed: same response pair, two questions, two instructions")
