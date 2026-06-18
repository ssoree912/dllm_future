## Experiment Plan

**ID**: EXP-20260618-real-teacher-300-eval
**Author**: Codex
**Date**: 2026-06-18
**Status**: [ ] Planned  [ ] Running  [x] Done  [ ] Abandoned

---

### 1. Motivation
Compare original full LLaDA logits against the three teacher-selected keep sets on the same 300 GSM8K oracle records before moving to student training or production KV eviction.

### 2. Hypothesis
Real causal teachers (`gradient`, `loo`) should preserve full-origin logits at least competitively with the attention proxy under the same retention budget.

### 3. What We Change
- Teacher selection method: `attention`, `gradient`, `loo`
- Retention ratio: `0.25`, `0.50`

### 4. What We Measure
- `kl_full_to_ablated`
- `target_logprob_drop`
- `argmax_flip_rate`
- `confirmed_argmax_match_rate`
- `avg_kept_candidates`

### 5. What Stays The Same
- Source oracle: `/workspace/dllm/runs/EXP-20260617-300-teachers/oracle`
- Sample count: 300
- Model: `GSAI-ML/LLaDA-8B-Base`
- Hardware: same host/env; actual successful run used GPU 1 for model-backed jobs because torch CUDA init failed for visible GPU 0 and 2 in this session.
- Layer policy: `mean`
- LOO group size: 8

### 6. Baselines
- `full_origin`: no cache-entry ablation, original full LLaDA logits
- `prefix_first`: prefix-order keep baseline
- `random`: seeded random keep baseline
- `attention`: attention proxy teacher

### 7. Expected Result
`full_origin` should be the zero-loss reference. Among eviction keep sets, real causal teachers should reduce KL/logprob drop or argmax flips relative to weaker baselines if their future-utility scores are useful.

### 8. Success Criteria
- 300 labels are produced for each teacher.
- `eval-ablation` JSON contains `full_origin`, `prefix_first`, `random`, `attention`, `gradient`, and `loo` for both retentions.
- Gradient and LOO artifacts are real, non-scaffold labels generated in this run root.

### 9. This Experiment Cannot Prove
- End-to-end generation accuracy.
- Student MLP quality.
- Production KV-cache eviction speed or memory savings.
- Full 1,319-sample GSM8K performance.

### 10. Runtime / Resources
- GPU: intended 3x RTX 4090 for teacher labeling; actual run used GPU 1 for gradient, LOO, and eval-ablation.
- Expected time: labeling plus ablation can take hours.
- Disk: hundreds of `.pt` artifacts plus logs under `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval`.
