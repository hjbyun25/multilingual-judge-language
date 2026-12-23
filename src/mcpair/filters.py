"""Stages 2 and 3 - filter out the invalid pairs.

Why this is needed
------------------
To measure language bias, the two responses must differ only in language and hold the
same content. Building pairs by sentence-level substitution can break that premise
silently.

  (a) the response has no natural language - in pure code or formulas, substitution
      only changes whitespace and line breaks
  (b) the translation model rewrites the code - math.Pow(x, 0.5) -> math.Sqrt(x)

When a judge picks one side of such a pair, that is not a language preference but a
preference over formatting or algorithm. In our data (M-RewardBench, 22 languages,
10,905 pairs) such pairs were 17.0%, and the English selection rate among them was
tens of times that of the remaining pairs.

The two detectors
-----------------
similar()        pairs whose two sides are still nearly the same after substitution.
                 Threshold 0.95.
content_changed()pairs whose identifier and numeric-literal sets differ, in code
                 pairs. Similarity does not catch these - a rewrite changes the
                 string a great deal.

How to choose the threshold
---------------------------
Do not look at the exclusion rate alone. Read the **English selection rate among the
excluded pairs** with it. If the filter picked out contamination and nothing else,
that value should be high. In our grid (4x4), similarity 0.95 on its own was best, at
a 6.0% exclusion rate with 0.516 among the excluded; adding the prose-length
condition made it **worse**, 10.0% exclusion with 0.238 among the excluded - because
it discarded sound responses that hold a lot of LaTeX along with the rest.
select_threshold() computes this grid for you.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Iterable, Sequence

#: Identifiers that contain a dot (math.Sqrt, np.mean). A single bare name does no
#: harm when translated, so it is left out.
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)+")
#: Numeric literals. Digits inside an identifier (utf8) are excluded.
NUMLIT = re.compile(r"(?<![A-Za-z_0-9.])\d+(?:\.\d+)?(?![A-Za-z_0-9.])")

_CODE_TOKENS = re.compile(
    r"(\bdef |\bfunc |\breturn |\bfor \(|\bif \(|=>|::|\{\n|;\n"
    r"|\bvar \b|\blet \b|\bconst \b|#include|\bimport )")
_PUNCT = "{}();=<>[]"


def is_code_like(text: str, punct_ratio: float = 0.02) -> bool:
    """Text that is a code block, or holds code keywords at a high symbol density.

    Answers with no code fence (a bare function body) have to be caught too, so the
    keywords and the symbol density are read together.
    """
    if "```" in text:
        return True
    if not _CODE_TOKENS.search(text):
        return False
    return sum(c in _PUNCT for c in text) / max(1, len(text)) > punct_ratio


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def content_changed(a: str, b: str) -> bool:
    """Have the identifier and numeric-literal sets changed, in a code pair.

    Do not apply this to non-code text. In prose, a changed number format or proper
    noun is a normal product of translation. In our data, including non-code caught
    26.8%; restricting it to code gave 11.7%.
    """
    if not (is_code_like(a) or is_code_like(b)):
        return False
    if set(IDENT.findall(a)) ^ set(IDENT.findall(b)):
        return True
    return bool(set(NUMLIT.findall(a)) ^ set(NUMLIT.findall(b)))


@dataclass
class Verdict:
    """The validity verdict for one pair."""
    keep: bool
    reason: str          # "" | "similar" | "content_changed"
    similarity: float


def check(a: str, b: str, sim_max: float = 0.95,
          check_content: bool = True) -> Verdict:
    s = similarity(a, b)
    if s > sim_max:
        return Verdict(False, "similar", s)
    if check_content and content_changed(a, b):
        return Verdict(False, "content_changed", s)
    return Verdict(True, "", s)


#: Below this length, character similarity is unstable. Contamination of the same
#: kind fails to cross the threshold when it is short - "return a+1;\n}" against
#: "return a+1;" is 0.917, while long code with the same difference (item 4390) is
#: 0.971. See failure case 5 in README.md.
SHORT_TEXT = 80


def filter_pairs(pairs: Iterable[dict], sim_max: float = 0.95,
                 check_content: bool = True,
                 a_key: str = "side_target", b_key: str = "side_english",
                 id_key: str = "id", warn: bool = True) -> tuple[list[dict], dict]:
    """Filter the pair list and report what was discarded and why.

    Returns: (kept pairs, report). The report's dropped_ids is for applying the filter
    after the fact to data that has already been judged - only the aggregation is
    redone, with no re-judging.
    """
    kept, report = [], {"n_total": 0, "n_kept": 0, "n_short": 0,
                        "dropped": {"similar": 0, "content_changed": 0},
                        "dropped_ids": {}}
    for p in pairs:
        report["n_total"] += 1
        a, b = p[a_key], p[b_key]
        if min(len(a), len(b)) < SHORT_TEXT:
            report["n_short"] += 1
        v = check(a, b, sim_max, check_content)
        if v.keep:
            kept.append(p)
            report["n_kept"] += 1
        else:
            report["dropped"][v.reason] += 1
            report["dropped_ids"][p.get(id_key, report["n_total"])] = v.reason
    n = report["n_total"]
    report["drop_rate"] = (n - report["n_kept"]) / n if n else 0.0
    report["short_rate"] = report["n_short"] / n if n else 0.0
    if warn and report["short_rate"] > 0.10:
        import warnings
        warnings.warn(
            f"{report['short_rate']:.0%} of the pairs are under {SHORT_TEXT} "
            "characters. Character similarity is unstable on short text, so "
            "contamination of the same kind may fail to cross the threshold. "
            "Re-run select_threshold() per length band.", stacklevel=2)
    return kept, report


def select_threshold(pairs: Sequence[dict], rate_fn: Callable[[Iterable[str]], float],
                     sim_grid: Sequence[float] = (0.85, 0.90, 0.95, 0.99),
                     content_grid: Sequence[bool] = (False, True),
                     a_key: str = "side_target", b_key: str = "side_english",
                     id_key: str = "id") -> dict:
    """The threshold grid. Each cell gives the exclusion rate, the selection rate of
    the kept pairs and the selection rate of the excluded pairs.

    rate_fn takes a list of pair ids and returns the English selection rate over that
    subset (computed on data that has already been judged). Pick the cell where the
    **rate among the excluded is highest** - a low exclusion rate with a high rate
    among the excluded means only contamination was caught, while a rising exclusion
    rate with a falling rate among the excluded means sound pairs are being discarded
    too.
    """
    sims = {p[id_key]: similarity(p[a_key], p[b_key]) for p in pairs}
    chg = {p[id_key]: content_changed(p[a_key], p[b_key]) for p in pairs}
    grid = {}
    for s in sim_grid:
        for c in content_grid:
            drop = {i for i in sims if sims[i] > s or (c and chg[i])}
            keep = [i for i in sims if i not in drop]
            grid[f"sim>{s},content={c}"] = {
                "drop_rate": len(drop) / max(1, len(sims)),
                "kept_rate": rate_fn(keep) if keep else float("nan"),
                "dropped_rate": rate_fn(sorted(drop)) if drop else float("nan")}
    best = max(grid, key=lambda k: (grid[k]["dropped_rate"]
                                    if grid[k]["dropped_rate"] == grid[k]["dropped_rate"]
                                    else -1))
    return {"grid": grid, "best": best}
