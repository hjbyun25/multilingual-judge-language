# Replication on further benchmarks

Condition A, the prompt-language reversal and the loss on B, measured on KUDGE, the chat
subset of MM-Eval, and LLMBar translated into four languages.

Run from the release root, next to `src/` and `runs/`. The shared modules in `src/` are
found automatically.

## Order

```
native_eligible.py                    pair eligibility on KUDGE and MM-Eval
llmbar_forward.py                     English -> ko/ja/de/ar for LLMBar
native_eligible.py --source llmbar    eligibility on those translations
native_cache.py                       target language -> English sentence cache
native_conditions.py --dataset        assemble S / A / B / C / X0 / X1
                                      (judge with audit.py or api_judge.py)
native_gate.py                        parse-failure and accuracy gate before analysis
native_result.py                      all reported numbers and the three criteria
```

`native_boot.py` holds the item-clustered bootstrap.

## Notes

- The corpora are not redistributed. KUDGE and MM-Eval come from the Hugging Face hub, and
  LLMBar from its own repository.
- MM-Eval's prompt column is a stringified list of turns, and the scripts parse it before
  translation.
- The translation-loss gate applies both overall and within each language.
- LLMBar shares some items with M-RewardBench. Excluding them leaves the results unchanged.
