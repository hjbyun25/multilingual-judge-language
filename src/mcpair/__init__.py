"""mcpair - a contrast-pair protocol for measuring categorical bias.

    from mcpair import filter_pairs, judge_pair, aggregate, q_star

See README.md for the full description. Swap out stage 1 of the five (substitution)
and the rest applies unchanged to other bias axes: language, format, dialect.
"""

from .filters import (IDENT, NUMLIT, Verdict, check, content_changed,
                      filter_pairs, is_code_like, select_threshold, similarity)
from .protocol import (PairResult, aggregate, judge_pair, q_star, run,
                       substitute, wilson)

__all__ = ["similarity", "content_changed", "is_code_like", "check",
           "filter_pairs", "select_threshold", "Verdict", "IDENT", "NUMLIT",
           "substitute", "judge_pair", "aggregate", "q_star", "wilson",
           "PairResult", "run"]
__version__ = "0.1.0"
