## Experiment Plan

**ID**: EXP-20260618-d2cache-budget-teacher-eval
**Date**: 2026-06-18

### Goal

Measure whether teacher top-K keep sets preserve full-origin LLaDA logits under the default d2Cache prompt cache budget.

### Setup

- Label root: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval`
- Model: `/workspace/dllm/.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/0f2787f2d87eac5eed8a087d5ecd24277e6255b2`
- Budget: `keep_count=32`, matching d2Cache `current_k=32`
- Samples: first run smoke `limit=10`, then `limit=300`
- Metrics: KL from full logits, target logprob drop, argmax flip rate, confirmed-token argmax match rate

### Interpretation

Lower KL and argmax flip indicate that the teacher-selected cache entries are closer to the full-origin computation at the same fixed cache slot budget.
