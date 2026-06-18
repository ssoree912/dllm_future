## Experiment Plan

**ID**: EXP-20260617-ablation-smoke
**Author**: Codex
**Date**: 2026-06-17
**Status**: [x] Planned  [x] Running  [x] Done  [ ] Abandoned

### 1. Motivation

Check whether teacher-selected prefix candidates preserve the original full-context LLaDA logits on a small sample before spending time on student training or full GSM8K evaluation.

### 2. Hypothesis

If a teacher score is useful, masking the evicted prefix candidates selected by that teacher should produce lower KL from the full-origin logits, lower confirmed-token logprob drop, and lower argmax flip rate than simple prefix-first or random keep sets at the same retention.

### 3. What We Change

- Keep-set method: full origin, prefix-first, random, attention, gradient, LOO.
- Retention: 0.25 and 0.50.
- Sample count: 10 label artifacts from the existing 300-sample oracle run.

### 4. What We Measure

- KL(full logits || masked-input logits).
- Confirmed-token logprob drop.
- Argmax flip rate versus full logits.
- Confirmed-token argmax match rate after masking.

### 5. What Stays The Same

- Model: `GSAI-ML/LLaDA-8B-Base`.
- Source artifacts: `/workspace/dllm/runs/EXP-20260617-300-teachers`.
- Decode window: 8 teacher-forced answer tokens.
- Masking policy: unkept prefix candidate tokens are replaced with the LLaDA mask token.

### 6. Baselines

- `full_origin`: no masking.
- `prefix_first`: keep earliest prefix candidates.
- `random`: deterministic random keep set.

### 7. Expected Result

Teachers should beat random and prefix-first if their scores identify candidates that preserve full-context logits. Attention may be strongest here because it is the only currently real captured teacher signal.

### 8. Success Criteria

- `eval-ablation` writes JSON for all methods and retentions.
- Result file ranks teachers against baselines by KL, target logprob drop, and argmax flip.
- Caveats explicitly state this is masked-input teacher-forced forward, not production KV-cache eviction.

### 9. What This Cannot Prove

- Actual GSM8K generation accuracy under KV-cache eviction.
- Real causal validity of gradient or LOO, because those labels are still scaffold implementations.
- Throughput or memory benefit.

### 10. Runtime / Resources

- GPU: 1 x RTX 4090.
- Expected time: model load plus about 100 short forward passes.
- Disk: small JSON output only; it reuses existing label artifacts.
