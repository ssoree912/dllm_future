## Experiment Plan

**ID**: EXP-20260617-300-teachers
**Author**: Codex
**Date**: 2026-06-17
**Status**: [x] Planned  [x] Running  [x] Done  [ ] Abandoned

### 1. Motivation

Run the first 300-sample GSM8K future-utility pipeline on real LLaDA oracle records and split the three teacher label jobs across the three available RTX 4090 GPUs.

### 2. Hypothesis

The 300 representative GSM8K subset can be collected as real LLaDA teacher-forced oracle records, and the three teacher label jobs can be generated independently over the same oracle artifacts.

### 3. What We Change

- Teacher label job: attention, gradient, leave-one-out.
- GPU assignment: one teacher job per GPU after shared oracle collection.
- Sample count: 300 representative GSM8K train rows.

### 4. What We Measure

- Oracle record count and schema loadability.
- Teacher artifact count per teacher.
- Teacher retained mass at retention 0.25.
- Wall-clock status and failures from each shard/job log.

### 5. What Stays The Same

- Model: `GSAI-ML/LLaDA-8B-Base`.
- Dataset: `../data/gsm8k/subsets/train_representative_300_seed42.jsonl`.
- Decode window: `max_decode_tokens=8`.
- Layers: 32.
- Sampling seed: 42.
- Hardware: 3 x RTX 4090.

### 6. Baselines

- Prefix-first retention baseline from `eval-teacher`.
- No external d2Cache baseline is used in this experiment.

### 7. Expected Result

All three teacher directories contain 300 label artifacts. Attention labels are from real captured attention. Gradient and LOO labels use the current scaffold implementations over the real oracle records and are not yet real model backward/ablation labels.

### 8. Success Criteria

- 300 oracle records are written and inspectable.
- Attention, gradient, and LOO label counts each equal 300.
- `eval-teacher --retention 0.25` emits JSON for all three teachers.
- No GPU collector or teacher process remains running after completion.

### 9. What This Cannot Prove

- H1/H2 causal teacher superiority, because gradient and LOO are not yet real LLaDA backward/ablation labels.
- Accuracy or throughput gains from actual KV eviction.
- Full 1,319-sample GSM8K test performance.

### 10. Runtime / Resources

- GPU: 3 x RTX 4090.
- Expected time: oracle collection dominates; teacher labels should be shorter.
- Disk: about 20 GB for 300 oracle records at 8 decode tokens and 32 layers.
