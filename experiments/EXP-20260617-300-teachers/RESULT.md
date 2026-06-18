## Experiment Result

**ID**: EXP-20260617-300-teachers
**Date**: 2026-06-17
**Status**: Done
**Run root**: `/workspace/dllm/runs/EXP-20260617-300-teachers`

### Artifact Counts

| Artifact | Count |
|---|---:|
| Oracle records | 300 |
| Attention labels | 300 |
| Gradient labels | 300 |
| LOO labels | 300 |

Run directory size: 33 GB.

### Teacher Evaluation

Retention: 0.25.

| Teacher | Count | Avg candidates | Avg decode tokens | Teacher retained mass | Prefix retained mass | Beats prefix rate |
|---|---:|---:|---:|---:|---:|---:|
| attention | 300 | 65.13 | 8.0 | 21.3115 | 6.5726 | 1.0000 |
| gradient | 300 | 65.13 | 8.0 | 13.9417 | 2.4656 | 0.9567 |
| loo | 300 | 65.13 | 8.0 | 16.3650 | 1.0300 | 1.0000 |

### Verification

- `tests.future_utility.test_label_loo`: 3 tests passed.
- `tests.future_utility.test_oracle_decode`: included in the focused regression run; 7 total tests passed.
- Full `tests/future_utility` discovery: 54 tests passed, 1 skipped.
- `eval-teacher --retention 0.25` emitted JSON for all three teacher directories.
- No `EXP-20260617-300-teachers` oracle or teacher process remains running.

### Notes

- Attention labels are generated from real captured LLaDA oracle attention records.
- Gradient and LOO labels are the current scaffold labelers over real oracle records, not yet real LLaDA backward and grouped ablation labels.
- The original LOO scaffold was CPU-bound because it recomputed full-vocabulary KL inside the layer/decode/sequence loop. It was replaced with the equivalent closed-form KL for the scaffold target-logit ablation, then LOO labels were regenerated from scratch.
