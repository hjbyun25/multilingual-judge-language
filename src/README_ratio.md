# Ratio sweep and accuracy-cost footings

Run from the release root, next to `runs/` and `src/`. Inputs are `runs/ratio_sweep/pairs_r*.jsonl`
and `audit_{judge}_r*.jsonl` for qwen2.5-32b, gemma3-27b and gpt-oss-120b.

1. `content_flags.py` per-ratio code check, writes `content_flags.json`
2. `ratio_final.py` condition A and both-orders accuracy on B and C by ratio, as CSV
3. `sweep_criteria.py` the two criteria of the sweep
4. `fig_ratio_sweep.py` the appendix figure from the CSV
5. `cost_both.py` accuracy cost on the both-orders footing
6. `loss_estimands.py` the cost on three footings side by side
