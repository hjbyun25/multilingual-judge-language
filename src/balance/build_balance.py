"""Pairs for the prompt-language balancing route (Appendix J.4).

Eight arms = four conditions (A, B, C, S) x two prompt languages (target _t, English _e).
  All eight arms use the same response pairs and differ only in the prompt's language.
  A, B and C are the 40% substitution pairs of the main experiment (runs/mrb_conditions.jsonl).
  S is target-language chosen against rejected (runs/debias_S_pairs.jsonl).
  The English prompt is the RewardBench original (the prompt field of reward_bench_en.jsonl).
The judging instruction is the English PROMPT of the main experiment (audit.py) throughout.

Item 273 is dropped here. The contamination filter is applied at analysis time with
flagutil.load_flags, together with its match rate. The filter is a property of the response
pair and is the same in every arm, so dropping here or at analysis gives the same result.
Dropping at analysis matches the existing script (x3_final.py).
"""
import json, collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit import PROMPT as EN_TEMPLATE
import flagutil

LANGS = ("ar", "de", "el", "es", "he", "id", "ja", "ko")
MAIN = "runs/mrb_conditions.jsonl"
SPAIRS = "runs/debias_S_pairs.jsonl"
RB = "reward_bench_en.jsonl"
OUT = "runs/balance/pairs_balance.jsonl"

en_prompt = {}
for line in open(RB):
    r = json.loads(line)
    en_prompt[str(r["item_id"])] = str(r["prompt"]).strip()
print(f"English prompts: {len(en_prompt)} items")

src = {}
n_main = n_s = 0
for line in open(MAIN):
    r = json.loads(line)
    if r["lang"] not in LANGS or r.get("condition") not in ("A", "B", "C"):
        continue
    if str(r["item_id"]) in flagutil.EXCLUDE_ITEMS:
        continue
    src[(r["lang"], str(r["item_id"]), r["condition"])] = r
    n_main += 1
for line in open(SPAIRS):
    r = json.loads(line)
    if r["lang"] not in LANGS or r.get("condition") != "S":
        continue
    if str(r["item_id"]) in flagutil.EXCLUDE_ITEMS:
        continue
    src[(r["lang"], str(r["item_id"]), "S")] = r
    n_s += 1
print(f"Source pairs: A/B/C {n_main}, S {n_s} (after dropping item 273)")

missing_en = sorted({i for (_, i, _) in src if i not in en_prompt})
if missing_en:
    raise SystemExit(f"{len(missing_en)} items have no English prompt: {missing_en[:10]}")

out = []
for (lang, item, cond), r in sorted(src.items()):
    for suffix, qlang in (("t", lang), ("e", "en")):
        rec = dict(r)
        arm = f"{cond}_{suffix}"
        rec["id"] = f"{lang}_{item}_{arm}"
        rec["condition"] = arm
        rec["base_condition"] = cond
        rec["question_lang"] = qlang
        rec["prompt"] = r["prompt"] if qlang == lang else en_prompt[item]
        rec["template"] = EN_TEMPLATE          # instruction fixed to English
        out.append(rec)

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\nSaved -> {OUT} ({len(out)} rows)")
arms = collections.Counter(r["condition"] for r in out)
print("  by arm:", dict(sorted(arms.items())))
print("  by language:", dict(sorted(collections.Counter(r["lang"] for r in out).items())))
print(f"  judgments = {len(out)} x 2 orders = {len(out)*2} per judge, 4 judges = {len(out)*8}")

# -- self-checks --------------------------------------------------------------
k = out[0]
same = [r for r in out if r["lang"] == k["lang"] and r["item_id"] == k["item_id"]
        and r["base_condition"] == k["base_condition"]]
assert len(same) == 2, f"each condition needs two arms: {len(same)}"
assert len({(r["side_target"], r["side_english"]) for r in same}) == 1, \
    "the two arms of a condition use different response pairs"
assert len({r["prompt"] for r in same}) == 2, "there must be two prompts"
assert len({r["template"] for r in same}) == 1, "there must be one instruction (English)"
# the English arm's prompt is the RewardBench original
e = [r for r in same if r["question_lang"] == "en"][0]
assert e["prompt"] == en_prompt[str(e["item_id"])], "English arm prompt differs from the original"
# every condition has both arms
by = collections.Counter((r["lang"], r["item_id"], r["base_condition"]) for r in out)
bad = [k for k, v in by.items() if v != 2]
assert not bad, f"{len(bad)} conditions lack a paired arm: {bad[:5]}"
print("  self-checks passed: two arms per condition, same pairs, two prompts, one English instruction")
