## Experiment Result

**ID**: EXP-20260617-ablation-smoke
**Completed**: 2026-06-17
**Actual Runtime**: under 1 minute after model cache was warm

### Result Summary

Lower is better for KL, target logprob drop, and argmax flip. Higher is better for confirmed argmax match.

| Retention | Method | Samples | Avg kept | KL full to ablated | Target logprob drop | Argmax flip | Confirmed argmax match |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.25 | full_origin | 10 | 62.7 | 0.0000 | 0.0000 | 0.0000 | 0.8875 |
| 0.25 | prefix_first | 10 | 16.2 | 0.3593 | -0.0371 | 0.1250 | 0.9500 |
| 0.25 | random | 10 | 16.2 | 0.6902 | 0.0947 | 0.2125 | 0.8500 |
| 0.25 | attention | 10 | 16.2 | 0.5579 | 0.0051 | 0.0875 | 0.8875 |
| 0.25 | gradient | 10 | 16.2 | 0.5016 | -0.1767 | 0.1000 | 0.9375 |
| 0.25 | loo | 10 | 16.2 | 0.5016 | -0.1767 | 0.1000 | 0.9375 |
| 0.50 | full_origin | 10 | 62.7 | 0.0000 | 0.0000 | 0.0000 | 0.8875 |
| 0.50 | prefix_first | 10 | 31.7 | 0.4067 | 0.0243 | 0.1125 | 0.9250 |
| 0.50 | random | 10 | 31.7 | 0.7317 | 0.3789 | 0.1250 | 0.8500 |
| 0.50 | attention | 10 | 31.7 | 0.3014 | 0.0297 | 0.0875 | 0.8750 |
| 0.50 | gradient | 10 | 31.7 | 0.4849 | -0.0678 | 0.1000 | 0.9250 |
| 0.50 | loo | 10 | 31.7 | 0.4849 | -0.0678 | 0.1000 | 0.9250 |

### Interpretation

- At retention 0.25, no teacher dominates all metrics. Prefix-first has the lowest KL, attention has the lowest argmax flip, and gradient/LOO have the highest confirmed argmax match.
- At retention 0.50, attention is the best teacher by KL and argmax flip, beating prefix-first and random on both.
- Gradient and LOO are identical in this run because both are still scaffold labelers over the same oracle records rather than real LLaDA backward/grouped-ablation labels.
- Random is consistently worse by KL, which is a useful sanity check that the comparison is not completely insensitive.

### Caveats

- This is a masked-input, teacher-forced forward comparison, not production KV-cache eviction.
- The answer tokens remain in the teacher-forced input, so confirmed-token match can improve after masking even when KL gets worse.
- Sample count is only 10; use this as a smoke test, not a paper result.

### Reproduction

```bash
cd /workspace/dllm/d_future
./experiments/EXP-20260617-ablation-smoke/run.sh
```

### Artifacts

- Raw JSON: `/workspace/dllm/runs/EXP-20260617-ablation-smoke/ablation_metrics.json`
