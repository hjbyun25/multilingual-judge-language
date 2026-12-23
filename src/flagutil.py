"""Flag-file lookup - stops the contamination filter from silently doing nothing.

We made the same mistake three times. The keys in the flag file are pair ids, and a pair
id carries its condition suffix ("ar_273_A"). The records doing the lookup carry a
different condition, so a literal key match finds nothing.

  gen_side.py          looked up "ar|273|A"    -> 0 matches, filter entirely void
  prompt_intervene.py  looked up "ar|273|A"    -> 0 matches, filter entirely void
  cross-experiment     looked up "ar_273_X0"   -> some matches, which is worse

The third is the dangerous one. The similarity file has its own X0 keys, so the match
rate is not zero and a guard like "stop if nothing matched" sails through. We came close
to publishing cross-experiment conversion counts computed with no filter at all
(1,126 against 1,117).

The filter is a property of the **response pair**; it has nothing to do with the
condition. So we normalise the condition suffix to A before looking up, and report the
match rate alongside the result.

Note - this normalisation is only for **looking pairs up in judgement records**.
Do not use it to compute the exclusion rate itself. The flag file holds 10,905 entries
keyed per condition, and the two sides of a pair differ by condition, so their
similarity differs too (A 11.5%, B 16.6%, C 15.0%, P 24.9%, 17.0% overall). Counting
with the normalised key reports all four conditions as A's 11.5% - which we did once.
"""

from __future__ import annotations

import json
import os
import re

COND_SUFFIX = re.compile(r"_(?:A|B|C|P|N|X\d[^_]*|[A-Z]{1,3}\d*)$")


def item_of(rec: dict) -> str | None:
    """Pull (language, item) out of a record as "lang_item"."""
    if rec.get("item_id") and rec.get("lang"):
        return f"{rec['lang']}_{rec['item_id']}"
    s = rec.get("id", "")
    if not s:
        return None
    s = COND_SUFFIX.sub("", s)
    return s or None


def flag_key(rec: dict) -> str | None:
    """The lookup key. The condition suffix is normalised to A."""
    it = item_of(rec)
    return f"{it}_A" if it else None


def load_flags(path: str, records, warn_below: float = 0.90):
    """Return the excluded set together with the match rate.

    Pass `records` and the function reports what share of them are found in the flag
    file. A low rate means the key format is wrong, so it raises - a zero match is not
    the only dangerous case, a partial match is worse.
    """
    if not path or not os.path.exists(path):
        return set(), 1.0
    d = json.load(open(path))
    excluded = {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}
    recs = list(records)
    hit = sum(1 for r in recs if flag_key(r) in d)
    rate = hit / len(recs) if recs else 1.0
    print(f"[flags] marked excluded {len(excluded)}/{len(d)}, "
          f"lookup matched {hit}/{len(recs)} ({rate:.1%})")
    if rate < warn_below:
        raise SystemExit(
            f"[flags] match rate {rate:.1%} is below {warn_below:.0%}. Check the key "
            f"format - flag keys are pair ids and carry a condition suffix. "
            f"For example {sorted(d)[:2]} against lookup keys "
            f"{[flag_key(r) for r in recs[:2]]}")
    return excluded, rate


def is_excluded(rec: dict, excluded: set) -> bool:
    k = flag_key(rec)
    return k is not None and k in excluded


# ---------------------------------------------------------------------------
# Item-level exclusion - the "the prompt names an output language" filter (item 273)
#
# We made the same class of mistake a fourth time. Local (vLLM) judgement records have
# no item_id field, only an id ("ar_273_A"). Only the API records carry item_id. So
#     str(r.get("item_id")) == "273"
# drops the item for the API judges and silently passes it through for the Qwen judges.
# Excluding it during generation but only partly during judging leaves the arms unequal
# again.
#
# So the default path reads the item out of the id, and we stop if nothing is dropped.
# ---------------------------------------------------------------------------

EXCLUDE_ITEMS = {"273"}   # its source text ends with "Please write in English language."


_DIGITS = re.compile(r"^\d+$")


def item_id_of(rec: dict) -> str | None:
    """Pull only the item id out of a record, from `id` when `item_id` is absent.

    Stripping one suffix does not work. Intervention ids carry two
    ("ar_2930_A_base"); strip one and the variant name ("base") is read as the item id,
    which makes the whole run look like five distinct items - we hit exactly that.
    Item ids are all digits, so we take the first all-digit token. That stays correct
    when the language code itself contains an underscore, as in "zho_Hant".
    """
    v = rec.get("item_id")
    if v is not None:
        return str(v)
    s = rec.get("id") or ""
    for tok in s.split("_"):
        if _DIGITS.match(tok):
            return tok
    return None


def drop_items(records, items=EXCLUDE_ITEMS, label="", require_hit=True):
    """Return the records with `items` removed. Stop if nothing was removed.

    Use require_hit=False only where the item genuinely is not in the data, such as a
    sub-experiment that selected its own items. The default is True, because silent
    voiding is the failure mode that costs the most.
    """
    recs = list(records)
    kept = [r for r in recs if item_id_of(r) not in items]
    n_drop = len(recs) - len(kept)
    print(f"[drop] {label or 'excluding'} {sorted(items)}: "
          f"removed {n_drop}/{len(recs)} records")
    if require_hit and n_drop == 0 and recs:
        raise SystemExit(
            f"[drop] {label}: nothing was removed. item_id may not be readable - "
            f"first record id={recs[0].get('id')!r} "
            f"item_id={recs[0].get('item_id')!r} -> {item_id_of(recs[0])!r}")
    return kept


def maybe_drop(records, label="", require_hit=True):
    """Drop those items only when the DROP_ITEMS environment variable is set.

    This lets an existing analysis script switch "exclude item 273" on and off with a
    single inserted line. With the variable unset it does nothing.

        DROP_ITEMS=273 python3 lang_table14.py ...

    It cross-checks against the id string, because we once read the item id wrongly out
    of an id that carried two suffixes.
    """
    spec = os.environ.get("DROP_ITEMS", "").strip()
    if not spec:
        return list(records)
    items = {x.strip() for x in spec.split(",") if x.strip()}
    recs = list(records)
    raw = sum(1 for r in recs
              if any(f"_{i}_" in str(r.get("id", "")) for i in items))
    kept = [r for r in recs if item_id_of(r) not in items]
    hit = len(recs) - len(kept)
    if raw != hit:
        raise SystemExit(f"[drop] {label}: {raw} records by id string but {hit} by "
                         f"item_id_of - the item id is being read wrongly.")
    print(f"[drop] {label or 'excluding'} {sorted(items)}: "
          f"removed {hit}/{len(recs)} records")
    return kept
