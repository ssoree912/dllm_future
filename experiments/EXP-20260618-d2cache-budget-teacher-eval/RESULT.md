## Experiment Result

**ID**: EXP-20260618-d2cache-budget-teacher-eval
**Completed**: 2026-06-18
**Run root**: `/workspace/dllm/runs/EXP-20260618-d2cache-budget-teacher-eval`

### Summary

This run evaluates teacher-selected keep sets with a fixed `keep_count=32`, matching the default d2Cache `current_k` cache slot setting.

The metric is full-origin logit preservation under teacher-forced masked-input replay, not end-to-end GSM8K exact-match generation.

| Method | Samples | Kept | Eff. Ret. | KL full->ablated | Target Drop | Argmax Flip | Confirmed Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_origin | 300 | 65.13 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9046 |
| prefix_first | 300 | 31.99 | 0.5422 | 0.4268 | -0.1200 | 0.1062 | 0.9333 |
| random | 300 | 31.99 | 0.5422 | 0.5306 | -0.0413 | 0.1092 | 0.9021 |
| attention | 300 | 31.99 | 0.5422 | 0.4940 | -0.0111 | 0.1129 | 0.8917 |
| gradient | 300 | 31.99 | 0.5422 | 0.4511 | 0.0012 | 0.1092 | 0.8888 |
| loo | 300 | 31.99 | 0.5422 | 0.3258 | -0.0865 | 0.0900 | 0.9183 |

### Interpretation

- LOO is closest to full origin by KL and argmax flip at the d2Cache default slot budget.
- Gradient improves over attention by KL but is still behind LOO.
- This matches the intended Q-ViK-style future-oracle direction: privileged future-dependent selection should preserve the full-origin computation better than prompt-order or attention-only alternatives.
- `Confirmed Match` is gold-token argmax match under teacher forcing, so it can exceed the full-origin row after masking; use KL and argmax flip as the direct closeness-to-full metrics.

### Caveat

Q-ViK Table 1 reports task performance, and its Future Oracle does not reuse the generated full-cache answer for evaluation. To reproduce that style exactly, the next run should use the same teacher top-32 keep sets inside end-to-end GSM8K generation and compare exact-match against full-origin LLaDA.

### Artifacts

- Smoke: `/workspace/dllm/runs/EXP-20260618-d2cache-budget-teacher-eval/eval_budget_keep32_limit10.json`
- 300-sample result: `/workspace/dllm/runs/EXP-20260618-d2cache-budget-teacher-eval/eval_budget_keep32_limit300.json`
- Reproduction script: `experiments/EXP-20260618-d2cache-budget-teacher-eval/run.sh`
