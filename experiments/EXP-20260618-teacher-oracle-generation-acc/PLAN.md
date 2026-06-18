## Experiment Plan

**ID**: EXP-20260618-teacher-oracle-generation-acc
**Author**: Codex
**Date**: 2026-06-18
**Status**: [x] Planned  [ ] Running  [x] Done  [ ] Abandoned

---

### 1. 동기 (Motivation)
The previous teacher evaluation measured full-logit preservation, not GSM8K task accuracy. This experiment measures actual generation exact match when teacher-selected top-32 prompt keys are masked during LLaDA generation.

### 2. 가설 (Hypothesis)
LOO oracle top-32 should stay closest to full-origin exact match because it was best by full-logit KL and argmax-flip proxy at the same d2Cache-style `current_k=32` budget.

### 3. 독립변수 (What we change)
- Method: `full_origin`, `attention`, `gradient`, `loo`
- Prompt-key visibility: full prompt vs teacher top-32 prompt keys

### 4. 종속변수 (What we measure)
- Primary metric: GSM8K flexible exact match
- Secondary metric: GSM8K strict exact match, average kept prompt tokens

### 5. 고정 조건 (What stays the same)
- Dataset: representative GSM8K test 300 rows from `EXP-20260618-gsm8k-acc-300`
- Prompt format: zero-shot `Question: ...\nAnswer:`
- Model: LLaDA-8B-Base
- Generation: vanilla, greedy, `max_new_tokens=256`, `block_length=256`
- Teacher budget: `keep_count=32`

### 6. 베이스라인
- `full_origin`: no teacher prompt-key mask
- `attention`: teacher top-32 prompt-key mask
- `gradient`: teacher top-32 prompt-key mask
- `loo`: teacher top-32 prompt-key mask

### 7. 예상 결과
LOO should degrade less than attention and gradient. All teacher methods may underperform full origin because only 32 prompt keys remain visible after the first decode step.

### 8. 판단 기준 (Success Criteria)
The run is valid if every method evaluates the exact same sample IDs and writes per-sample predictions plus aggregate strict/flexible exact-match metrics.

### 9. 이 실험으로 증명할 수 없는 것
This is not a memory/throughput measurement. The oracle cache masks prompt keys during generation but does not yet prove production KV memory savings.

### 10. 예상 런타임 / 리소스
- GPU: one RTX 4090 for smoke; full 300 can be sharded later
- Expected smoke time: minutes
- Expected full 300 time: hours per method with current vanilla decoding
- Disk: label artifacts plus JSONL predictions
