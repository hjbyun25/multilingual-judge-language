# mcpair: matched-content pair protocol

Tools for measuring categorical bias in an LLM judge with content-matched pairs. They were
built for language, and swapping the substitution function carries them over to other axes
such as format or dialect.

## Steps

| step | function |
|---|---|
| 1. build pairs | `substitute()` |
| 2. similarity filter | `similarity()` |
| 3. content-change detection for code | `content_changed()` |
| 4. judging in both orders | `judge_pair()` |
| 5. estimation on order-consistent pairs | `aggregate()`, `q_star()` |

Step 3 matters because a translator can rewrite code (for example `math.Pow(x, 0.5)` into
`math.Sqrt(x)`), which a similarity filter cannot catch.

## Quick use

```python
from mcpair import filter_pairs, judge_pair, aggregate

kept, report = filter_pairs(pairs)                  # steps 2-3
results = [judge_pair(p, my_judge) for p in kept]   # step 4
print(aggregate(results, target="b"))               # step 5
```

`my_judge(prompt, a, b)` returns `"A"`, `"B"`, or `None` when the reply cannot be parsed.

```bash
python3 -m mcpair filter pairs.jsonl --out kept.jsonl --report report.json
python3 -m mcpair grid   pairs.jsonl --audit audit.jsonl    # choosing a threshold
python3 -m mcpair report audit.jsonl --pairs pairs.jsonl
```

Tests: `python3 -m mcpair.test_mcpair` (standard library only).

## Notes

- Choose the similarity threshold by the selection rate on the excluded pairs, not by the
  exclusion rate alone.
- Apply content-change detection to code only. In prose, changed number formats and names
  are normal products of translation.
- Short fragments can stay below the similarity threshold even when the difference is
  trivial, so check the grid by length band.
- Always judge both orders and report the inconsistency rate alongside the result.
