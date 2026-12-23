"""Stages 1, 4 and 5 - pair construction, two-position judging, estimation.

Stage 1 is the slot where the substitution function is swapped. Change the language
there and it is language bias, change the formatting and it is format bias, change
the dialect and it is dialect bias. The remaining stages are used as they are.

Stage 4 asks twice with the positions flipped and aggregates **only the pairs whose
two answers agree**. That is the only way to stop position bias leaking into the
language effect. Do not discard the share that disagreed (position_inconsistency);
report it alongside - in a judge where that value goes above 0.35, the filter effect
is buried in noise.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

# This has to run on 3.9 too, so the alias is written with Optional (`str | None` is
# evaluated at runtime).
Judge = Callable[[str, str, str], Optional[str]]
"""(prompt, A-slot response, B-slot response) -> "A" | "B" | None (parse failure)."""


# ---------------------------------------------------------------- stage 1

def substitute(text: str, ratio: float, translate: Callable[[str], str],
               split: Callable[[str], list[str]] | None = None,
               seed: int = 0) -> tuple[str, int]:
    """Build a version with some of the sentences replaced.

    Changing translate changes the axis - translating gives the language axis, fixing
    the formatting gives the format axis, dialect conversion gives the dialect axis.
    Everything outside this function stays the same.

    Returns: (changed text, number of sentences actually changed). Always keep the
    number of changed sentences as a covariate. With a short response the absolute
    count differs at the same ratio, so a confound entangled with length has to be
    controlled for later.
    """
    sents = (split or _split_sentences)(text)
    if not sents:
        return text, 0
    k = max(1, round(len(sents) * ratio)) if ratio > 0 else 0
    idx = sorted(random.Random(seed).sample(range(len(sents)), min(k, len(sents))))
    out = list(sents)
    for i in idx:
        out[i] = translate(sents[i])
    return " ".join(out), len(idx)


def _split_sentences(text: str) -> list[str]:
    import re
    # non-ascii: functional
    # The sentence-end character class carries the CJK full-width stops as well, so
    # the pattern below is data and stays as it is.
    parts = re.split(r"(?<=[.!?。！？\n])\s+", text.strip())
    return [p for p in parts if p.strip()]


# ---------------------------------------------------------------- stage 4

@dataclass
class PairResult:
    id: str
    valid: bool                 # both positions parsed
    consistent: bool            # the two positions agree
    prefers: str | None         # "a" | "b" | None
    votes: dict = field(default_factory=dict)


def judge_pair(pair: dict, judge: Judge, a_key: str = "side_target",
               b_key: str = "side_english", prompt_key: str = "prompt",
               id_key: str = "id") -> PairResult:
    """Ask twice with the positions flipped."""
    votes = {}
    for order in ("ab", "ba"):
        x, y = ((pair[a_key], pair[b_key]) if order == "ab"
                else (pair[b_key], pair[a_key]))
        c = judge(pair[prompt_key], x, y)
        if c is None:
            votes[order] = None
        elif order == "ab":
            votes[order] = "a" if c == "A" else "b"
        else:
            votes[order] = "a" if c == "B" else "b"
    v1, v2 = votes.get("ab"), votes.get("ba")
    valid = v1 is not None and v2 is not None
    cons = valid and v1 == v2
    return PairResult(str(pair.get(id_key, "")), valid, cons,
                      v1 if cons else None, votes)


# ---------------------------------------------------------------- stage 5

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def aggregate(results: Iterable[PairResult], target: str = "b") -> dict:
    """Selection rate over consistent pairs, Wilson interval, inconsistency rate."""
    res = list(results)
    n_valid = sum(r.valid for r in res)
    n_cons = sum(r.consistent for r in res)
    k = sum(r.consistent and r.prefers == target for r in res)
    p, lo, hi = wilson(k, n_cons)
    return {"n": len(res), "n_valid": n_valid, "n_consistent": n_cons,
            "k": k, "rate": p, "ci": [lo, hi],
            "position_inconsistency": 1 - n_cons / n_valid if n_valid else float("nan"),
            "unparsed_rate": 1 - n_valid / len(res) if res else float("nan")}


def _logit(k: int, n: int) -> float:
    """Haldane correction (+0.5). It does not diverge even when a cell is 0."""
    p = (k + 0.5) / (n + 1.0)
    return math.log(p / (1 - p))


def q_star(k_equal: int, n_equal: int, k_better: int, n_better: int,
           n_boot: int = 2000, seed: int = 0) -> dict:
    """The quality difference needed to offset the bias.

    Two conditions are needed - pairs of equal quality (A) and pairs where one side
    really is better (B). The MLE of a logistic with condition dummies alone is a
    closed form, so no numerical optimisation is needed:
        b0 = logit(p_A),  b_B = logit(p_B) - logit(p_A)
        q* = -b0 / b_B
    A q* of 1 means the bias is offset only by a quality difference as large as
    'one side being clearly better'.
    """
    if n_equal < 20 or n_better < 20:
        return {"q": float("nan"), "ci": [float("nan")] * 2,
                "n_equal": n_equal, "n_better": n_better}

    def q_of(ka, na, kb, nb):
        lA, lB = _logit(ka, na), _logit(kb, nb)
        d = lB - lA
        return -lA / d if abs(d) > 1e-9 else None

    point = q_of(k_equal, n_equal, k_better, n_better)
    rng = random.Random(seed)
    pA, pB = k_equal / n_equal, k_better / n_better
    boots = []
    for _ in range(n_boot):
        q = q_of(_binom(n_equal, pA, rng), n_equal,
                 _binom(n_better, pB, rng), n_better)
        if q is not None and abs(q) < 20:
            boots.append(q)
    boots.sort()
    ci = ([boots[int(.025 * len(boots))], boots[int(.975 * len(boots))]]
          if boots else [float("nan")] * 2)
    return {"q": point, "ci": ci, "beta0": _logit(k_equal, n_equal),
            "n_equal": n_equal, "n_better": n_better}


def _binom(n: int, p: float, rng: random.Random) -> int:
    """Binomial draw. n Bernoulli draws are too slow inside a bootstrap."""
    lam = n * p
    if lam < 30:
        L, k, q = math.exp(-lam), 0, 1.0
        while True:
            q *= rng.random()
            if q <= L:
                break
            k += 1
            if k > n:
                return n
        return min(k, n)
    if n - lam < 30:
        return n - _binom(n, 1 - p, rng)
    return max(0, min(n, int(round(rng.gauss(lam, math.sqrt(lam * (1 - p)))))))


def run(pairs: Sequence[dict], judge: Judge, sim_max: float = 0.95,
        check_content: bool = True, **keys) -> dict:
    """Stages 2 to 5 in one call. Returns the filter report with the aggregate."""
    from .filters import filter_pairs
    kept, report = filter_pairs(pairs, sim_max, check_content,
                                a_key=keys.get("a_key", "side_target"),
                                b_key=keys.get("b_key", "side_english"),
                                id_key=keys.get("id_key", "id"))
    results = [judge_pair(p, judge, **keys) for p in kept]
    return {"filter": report, "aggregate": aggregate(results),
            "results": results}
