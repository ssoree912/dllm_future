## Experiment Result

**ID**: EXP-20260617-real-teacher-smoke
**Date**: 2026-06-17
**Status**: 10-sample smoke done; 300-sample rerun not run
**Actual Runtime**: seconds per smoke label command after model cache load; T6 LOO retry completed in 6 seconds

---

### Result Summary

| Artifact / Check | Records | Value | Evidence |
|---|---:|---:|---|
| Oracle records | 10 | 10 symlinks to real 300-run oracle records | `.omo/evidence/task-6-loo-smoke.txt` |
| Attention labels | 10 | 10 `.pt` files in `labels_attention` | `.omo/evidence/task-7-attention-baseline.txt` |
| Gradient labels | 10 | 10 `.pt` files in `labels_gradient_real` | `.omo/evidence/task-5-gradient-smoke.txt` |
| LOO labels | 10 | 10 `.pt` files in `labels_loo_real` | `.omo/evidence/task-6-loo-smoke.txt` |
| Ablation smoke | 10 | retentions `0.25` and `0.50` | `.omo/evidence/task-8-real-ablation.json` |
| 300-sample rerun | 300 | not run for this real-teacher experiment | `run_300.sh` is documented only |

### Workflow

1. Reuse `oracle_10`, a local symlink set pointing at 10 real LLaDA oracle records from `/workspace/dllm/runs/EXP-20260617-300-teachers/oracle`.
2. Run attention, gradient, and LOO real labelers into experiment-local directories with `run.sh`.
3. Maintain `labels_gradient -> labels_gradient_real` and `labels_loo -> labels_loo_real` symlinks because `eval-ablation` resolves teacher directories by `labels_{teacher}`.
4. Run 10-sample teacher/ablation checks only after all three label directories exist.
5. Use `run_300.sh` for a later 300-sample real-label regeneration into `/workspace/dllm/runs/EXP-20260617-real-teacher-300` by default.

### Label Verification

- Attention labels come from captured oracle attention and record metadata `uses_attention_at_inference=false`, `value_weighted=false`.
- Gradient labels use real gradient capture metadata: `gradient_capture=post_cache_kv`, `gradient_objective=real_llada_confirmed_logprob`; validation found 10 finite, non-flat outputs.
- LOO labels use `loo_mode=real_teacher_forced_grouped_ablation`, `loo_group_size=8`, and `kl_direction=full||ablated` in every output label.
- LOO per-record group counts were `5, 6, 7, 8, 10, 11, 14`.
- The old 300-sample run at `/workspace/dllm/runs/EXP-20260617-300-teachers` was not used as an output target.

### Ablation Comparison

Completed: 2026-06-17

The real-label ablation comparison was run on `experiments/EXP-20260617-real-teacher-smoke` with `--limit 10`, retentions `0.25` and `0.50`, and layer policy `mean`. The exact stdout JSON is recorded at `.omo/evidence/task-8-real-ablation.json`; transcript and validation notes are recorded at `.omo/evidence/task-8-real-ablation.txt`.

| Retention | Method | KL full to ablated | Target logprob drop | Argmax flip rate | Confirmed argmax match |
|-----------|--------|--------------------|---------------------|------------------|------------------------|
| 0.25 | attention | 0.5579390734434128 | 0.005099912732839584 | 0.0875 | 0.8875 |
| 0.25 | full_origin | 0.0 | 0.0 | 0.0 | 0.8875 |
| 0.25 | gradient | 0.3065551698207855 | 0.026430119201540946 | 0.075 | 0.8875 |
| 0.25 | loo | 0.5030177719891071 | -0.10024663284420968 | 0.1125 | 0.9625 |
| 0.25 | prefix_first | 0.35932871848344805 | -0.03707002215087414 | 0.125 | 0.95 |
| 0.25 | random | 0.6901842936873436 | 0.09467739574611186 | 0.2125 | 0.85 |
| 0.50 | attention | 0.3014140475541353 | 0.029739241115748882 | 0.0875 | 0.875 |
| 0.50 | full_origin | 0.0 | 0.0 | 0.0 | 0.8875 |
| 0.50 | gradient | 0.3229025933891535 | 0.006676477612927556 | 0.1375 | 0.8375 |
| 0.50 | loo | 0.36999498642981055 | -0.13707602135837077 | 0.1 | 0.9375 |
| 0.50 | prefix_first | 0.406708075851202 | 0.024319661408662797 | 0.1125 | 0.925 |
| 0.50 | random | 0.7316585160791874 | 0.37889929451048376 | 0.125 | 0.85 |

Coverage check: both retentions contain exactly `attention`, `gradient`, `loo`, `prefix_first`, `random`, and `full_origin`. Gradient and LOO labels were byte-compared by filename: `total=10 identical=0 different=10`.

### Reproduction Commands

```bash
# 10-sample smoke labels and eval-teacher checks.
sh experiments/EXP-20260617-real-teacher-smoke/run.sh

# 10-sample ablation smoke used by T8.
HF_HOME=/workspace/dllm/.hf_cache CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/opt/conda/envs/d2cache/bin/python -m future_utility.oracle_cli eval-ablation \
  --labels-root experiments/EXP-20260617-real-teacher-smoke \
  --limit 10 \
  --retention 0.25 \
  --retention 0.50

# 300-sample real-label rerun after smoke passes. This has not been run here.
sh experiments/EXP-20260617-real-teacher-smoke/run_300.sh
```

### Artifacts

- Plan: `experiments/EXP-20260617-real-teacher-smoke/PLAN.md`
- Smoke rerun script: `experiments/EXP-20260617-real-teacher-smoke/run.sh`
- 300 rerun script: `experiments/EXP-20260617-real-teacher-smoke/run_300.sh`
- Oracle smoke records: `experiments/EXP-20260617-real-teacher-smoke/oracle_10/`
- Attention labels: `experiments/EXP-20260617-real-teacher-smoke/labels_attention/`
- Gradient labels: `experiments/EXP-20260617-real-teacher-smoke/labels_gradient_real/`
- LOO labels: `experiments/EXP-20260617-real-teacher-smoke/labels_loo_real/`
- Ablation evidence: `.omo/evidence/task-8-real-ablation.json`

### Caveats

- This is a 10-record smoke test, not a full performance or quality comparison.
- The scaffold-vs-real caveat is resolved only for newly generated labels under `EXP-20260617-real-teacher-smoke`.
- Old 300 labels under `/workspace/dllm/runs/EXP-20260617-300-teachers` may include scaffold gradient or LOO labels unless regenerated.
- The 300-sample real-label rerun is not marked done; no 300-label real rerun artifact was verified for this experiment.
- No MLP student training was run or claimed by this real-teacher smoke experiment; legacy `EXP-20260617-score-validation` student artifacts are out of scope and are not evidence for this pipeline.
- The first T6 LOO wrapper failed before Python entry because `/usr/bin/time` is absent; the command was rerun unchanged with Bash timing.
