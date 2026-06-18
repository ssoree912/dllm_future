## Experiment Plan

**ID**: EXP-20260617-real-teacher-smoke
**Author**: Codex
**Date**: 2026-06-17
**Status**: [x] Planned  [x] Running  [x] Done for 10-sample smoke  [ ] Done for 300-sample rerun  [ ] Abandoned

---

### 1. Motivation

Validate the real teacher labelers on a small, inspectable GSM8K subset before regenerating larger teacher artifacts. The earlier 300-sample run proved the oracle and label plumbing, but its gradient and LOO artifacts may include scaffold labels unless regenerated after the real teacher implementations.

### 2. Hypothesis

The existing 10 real LLaDA oracle records can produce usable attention, gradient, and LOO teacher artifacts with real teacher metadata and non-scaffold score structure, and those artifacts can feed the local teacher and ablation evaluators.

### 3. What We Change

- Teacher label source: real attention labels, real gradient labels, and real teacher-forced grouped LOO labels.
- Output location: experiment-local label directories under `experiments/EXP-20260617-real-teacher-smoke/`.
- LOO group size: `8` candidates per grouped ablation.
- Optional rerun scale: 10-record smoke first, then 300-record rerun only after smoke verification.

### 4. What We Measure

- Label artifact count for each teacher.
- Teacher metadata proving the intended real-label contracts.
- `eval-teacher` retained-mass smoke metrics.
- `eval-ablation` masked-input smoke metrics when available.
- Whether any 300-label rerun has actually been executed.

### 5. What Stays The Same

- Model: `GSAI-ML/LLaDA-8B-Base`.
- Smoke records: `experiments/EXP-20260617-real-teacher-smoke/oracle_10`.
- Smoke sample count: 10 oracle records.
- Decode window in the source oracle records: 8 decode tokens.
- Layers in the source oracle records: 32.
- Environment: `/opt/conda/envs/d2cache/bin/python`, `PYTHONPATH=src`, `HF_HOME=/workspace/dllm/.hf_cache`.

### 6. Baselines

- Attention labels from captured oracle attention.
- Prefix-first and random retention baselines in `eval-teacher` / `eval-ablation`.
- Full-origin unpruned baseline in `eval-ablation`.

### 7. Expected Result

All three smoke label directories contain 10 `.pt` files. Gradient labels contain real gradient metadata and non-flat scores. LOO labels contain `real_teacher_forced_grouped_ablation`, `loo_group_size=8`, and `kl_direction=full||ablated`. The 300 rerun remains not done until `run_300.sh` is explicitly executed and verified.

### 8. Success Criteria

- `run.sh` can regenerate attention, gradient, and LOO labels for the 10 smoke records.
- `labels_attention`, `labels_gradient_real`, and `labels_loo_real` each contain 10 labels.
- The scaffold-vs-real caveat is resolved for newly generated labels under this experiment directory.
- The old `/workspace/dllm/runs/EXP-20260617-300-teachers` labels are not overwritten by the smoke run.
- 300-sample rerun status is kept as not done unless verified 300 real labels per teacher exist in the rerun output root.

### 9. What This Cannot Prove

- End-to-end GSM8K accuracy or KV eviction throughput.
- Teacher superiority beyond the 10-record smoke subset.
- That old 300-sample labels are real; those may include scaffold gradient or LOO labels unless regenerated.
- That the 300-sample rerun is complete; this plan only documents the command path.

### 10. Runtime / Resources

- GPU: one CUDA-visible GPU is sufficient for smoke; `run.sh` allows per-teacher GPU overrides.
- Expected smoke time: seconds to minutes depending on model cache and GPU availability.
- Expected 300 rerun time: longer than smoke; run only after smoke passes.
- Disk: smoke artifacts are small; 300 rerun writes to `/workspace/dllm/runs/EXP-20260617-real-teacher-300` by default.
