# Multilingual LLM Judges Reward Agreement with the Prompt's Language

Code for the paper [Multilingual LLM Judges Reward Agreement with the Prompt's Language](https://arxiv.org/abs/2612.39126) (arXiv:2612.39126).

## Contents

```
src/              pair construction, judging and analysis
src/mcpair/       the matched-content pair protocol and its filters (own README)
src/native/       replication on KUDGE, MM-Eval and LLMBar (own README)
src/human_check/  sampling, sheets and analysis for the Korean and Chinese human checks
src/extra/        common analysis populations, second translator, rater sensitivity,
                  covariate effect sizes
docs/             rater instructions for the human checks
scripts/          example runners
```

## Setup

```bash
pip install -r requirements.txt
export LANGJUDGE_ROOT=/path/to/workdir        # defaults to the current directory
export DEEPINFRA_API_KEY=...                  # only for the API judges (api_judge.py)
```

None of the corpora are redistributed. M-RewardBench, KUDGE and MM-Eval are loaded from the
Hugging Face hub, and LLMBar from its own repository. Open-weight judges are local
checkpoints addressed by path, and the defaults in the scripts are placeholders.

## Pipeline

1. **Build.** `gen_conditions.py` writes the A/B/C/P pair file.
2. **Filter.** `mcpair/` and `refilter.py` remove near-identical pairs and code pairs whose
   content changed in translation. Run them before any analysis that reads the flag file.
3. **Judge.** `audit.py` (local models through vLLM), `api_judge.py` (hosted endpoint) and
   `audit_base.py` (base models, from log-probabilities). Every pair is judged in both orders.
4. **Analyse.** The `*_table`, `*_boot` and `*_check` scripts. Each states its pair set and
   baseline in its header.

`scripts/run_pipeline.sh` runs the main sequence.

## Where each result comes from

| result | script |
|---|---|
| main condition tables | `lang_table14.py`, `judge_lang_table.py` |
| contamination filter and exclusion rate | `mcpair/`, `refilter.py`, `filter_grid_recompute.py` |
| prompt-only reversal and the French-source design | `x3_final.py`, `gen_cross_pivot.py`, `cluster_boot_all.py` |
| mixing contrast on common analysis populations | `extra/common_population.py` |
| second translator | `extra/second_translator_pairs.py`, `extra/second_translator_compare.py`, `extra/second_translator_length.py` |
| question language against instruction language | `x2x2/` |
| accuracy cost and its footings | `cost_both.py`, `loss_estimands.py` |
| human checks | `human_check/`, `extra/rater_sensitivity.py` |
| real Arena pairs, prompt swap and rankings | `arena/` (`scripts/run_arena.sh`) |
| debiasing routes | `calibrate.py`, `prompt_intervene.py`, `gen_m1.py`, `build_m3_pairs.py`, `balance/` |
| base against instruction-tuned models | `audit_base.py`, `base_full_table.py` |
| replication on further benchmarks | `native/` |
| dedicated judge and reward models | `rm/` |
| round-trip control for condition B | `brt/` |
| substitution-ratio sweep | `ratio_final.py`, `sweep_criteria.py` (see `src/README_ratio.md`) |
| language-level covariates | `lang_covariates.py`, `appendix_k.py`, `extra/covariate_effects.py` |
| item-clustered intervals | `cluster_ci.py`, `cluster_boot_all.py` |

Section numbers in some script headers refer to an earlier draft of the paper.

The rater judgments from the human checks are not released, since the raters consented to
their use in this study but not to public distribution.

## Citation

```bibtex
@misc{byun2026multilingual,
  title         = {Multilingual {LLM} Judges Reward Agreement with the Prompt's Language},
  author        = {Byun, Hyunjung and Kim, Minkyoung and Choi, Yoonhyuk and Jang, Beakcheol},
  year          = {2026},
  eprint        = {2612.39126},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.39126}
}
```

## License

Apache License 2.0. See `LICENSE`.
