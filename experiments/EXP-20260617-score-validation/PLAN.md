## Experiment Plan

**ID**: EXP-20260617-score-validation
**Author**: Codex
**Date**: 2026-06-17
**Status**: Legacy / out of scope for `.omo/plans/real-future-utility-teachers.md`; retained for prior student-score validation history.

Scope note: this plan predates and is not part of the current
`real-future-utility-teachers` work plan. It describes prior student-score
validation using MLP student training over the old 300-label artifacts. Those
student scripts and run artifacts are not evidence for the real attention,
gradient, or grouped-LOO teacher pipeline, and the current real-teacher plan did
not run or claim this student training.

### 1. Motivation

Legacy motivation: validate whether the 300-sample teacher labels from
`EXP-20260617-300-teachers` could be distilled into the then-current
attention-free student scorer and reproduced on held-out records. This is not a
motivation, task, or success criterion for `.omo/plans/real-future-utility-teachers.md`.

### 2. Hypothesis

Legacy hypothesis: if the teacher score is learnable from hidden states, a small
MLP trained on 240 label artifacts should recover meaningful top-k overlap and
retained teacher utility on the remaining 60 artifacts. This hypothesis belongs
only to this legacy student-score validation record.

### 3. What We Change

- Teacher source: attention, gradient, LOO.
- Legacy student checkpoint: one MLP scorer per teacher; not part of the current
  real-teacher plan.
- Retention: 0.10, 0.25, 0.50.

### 4. What We Measure

- Held-out student top-k overlap with teacher top-k.
- Held-out student retained teacher utility mass.
- Teacher top-k retained mass and prefix-first retained mass.
- Whether student scoring uses attention at inference.

### 5. What Stays The Same

- Source labels: `/workspace/dllm/runs/EXP-20260617-300-teachers`.
- Dataset: 300 representative GSM8K train rows.
- Split: deterministic 240 train / 60 validation, seed 42.
- Model features: LLaDA oracle hidden states from the label artifacts.

### 6. Baselines

- Teacher top-k retention.
- Prefix-first retention.

### 7. Expected Result

Attention should be the easiest label to reproduce. Gradient and LOO may be weaker because they are still scaffold labelers rather than real LLaDA backward/ablation labels.

### 8. Success Criteria

- Legacy-only train and validation splits are created for all three teachers.
- A legacy-only student checkpoint is written for each teacher.
- Legacy-only held-out eval JSON exists for all teachers and retentions.
- Result file clearly separates student-score validation from real KV-evicted task accuracy.

These criteria are intentionally not success criteria for
`.omo/plans/real-future-utility-teachers.md`.

### 9. What This Cannot Prove

- Anything about the current real gradient/LOO teacher implementation, because
  this is a prior student-score validation record over old 300-label artifacts.
- GSM8K answer accuracy under actual KV eviction.
- Throughput or memory gains from production cache mutation.
- Causal validity of gradient/LOO, because those two labels are still scaffold implementations.

### 10. Runtime / Resources

- GPU: not required by the current student trainer.
- Expected time: dominated by loading label artifacts and full-batch scorer training.
- Disk: split symlinks plus student checkpoints and JSON summaries.

### 11. Current Plan Boundary

- `.omo/plans/real-future-utility-teachers.md` explicitly excludes MLP student
  training.
- The current real-teacher smoke experiment is
  `experiments/EXP-20260617-real-teacher-smoke`.
- Existing files under `/workspace/dllm/runs/EXP-20260617-score-validation` are
  retained as legacy artifacts only and are not current-plan evidence.
