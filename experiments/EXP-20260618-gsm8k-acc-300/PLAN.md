## Experiment Plan

**ID**: EXP-20260618-gsm8k-acc-300
**Author**: Codex
**Date**: 2026-06-18
**Status**: [ ] Planned  [ ] Running  [x] Done  [ ] Abandoned

---

### 1. 동기 (Motivation)
Measure real GSM8K exact-match accuracy after fixing the CUDA/Python environment mismatch.

### 2. 가설 (Hypothesis)
The d2cache conda environment can run LLaDA-8B-Base generation on CUDA and produce valid lm_eval exact_match results.

### 3. 독립변수 (What we change)
- Evaluation shard: representative 300 split into 3 disjoint 100-sample shards.

### 4. 종속변수 (What we measure)
- Main metric: `exact_match,flexible-extract`
- Secondary metric: `exact_match,strict-match`, throughput, latency, peak memory.

### 5. 고정 조건 (What stays the same)
- Dataset: first 300 rows from `test_representative_500_seed42.jsonl`
- Model: LLaDA-8B-Base
- Generation: vanilla, `max_new_tokens=256`, `block_length=256`, greedy
- Seed: 42
- Environment: `/opt/conda/envs/d2cache/bin/python`, `PYTHONPATH=src`

### 6. 베이스라인
- Original full LLaDA generation without teacher eviction.

### 7. 예상 결과
The run should complete with non-empty `results.json` files for all 3 shards.

### 8. 판단 기준 (Success Criteria)
All shard runs exit 0 and aggregate to exactly 300 evaluated samples.

### 9. 이 실험으로 증명할 수 없는 것
This does not measure teacher eviction exact_match because teacher keep sets are not wired into the generation/cache path yet.

### 10. 예상 런타임 / 리소스
- GPU: 3x RTX 4090, one shard per GPU
- Expected time: roughly 1.8-2.2 hours based on 1-sample smoke
- Disk: small JSON/log artifacts plus lm_eval sample logs
