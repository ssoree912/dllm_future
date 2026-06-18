## Experiment Result

**ID**: EXP-20260618-real-teacher-300-eval
**Completed**: 2026-06-18
**Run root**: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval`

---

### Result Summary

All methods used the same 300 GSM8K oracle records from `/workspace/dllm/runs/EXP-20260617-300-teachers/oracle`.

| Retention | Method | Samples | Kept Cand. | KL full->ablated | Target Logprob Drop | Argmax Flip | Confirmed Argmax Match |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.25 | full_origin | 300 | 65.13 | 0.0000 | 0.0000 | 0.0000 | 0.9046 |
| 0.25 | prefix_first | 300 | 16.66 | 0.4725 | -0.0957 | 0.1121 | 0.9333 |
| 0.25 | random | 300 | 16.66 | 0.6083 | -0.0910 | 0.1154 | 0.9113 |
| 0.25 | attention | 300 | 16.66 | 0.6368 | -0.1179 | 0.1150 | 0.9146 |
| 0.25 | gradient | 300 | 16.66 | 0.5239 | -0.0838 | 0.1054 | 0.9096 |
| 0.25 | loo | 300 | 16.66 | 0.4809 | -0.0967 | 0.1054 | 0.9258 |
| 0.50 | full_origin | 300 | 65.13 | 0.0000 | 0.0000 | 0.0000 | 0.9046 |
| 0.50 | prefix_first | 300 | 32.82 | 0.4032 | -0.1048 | 0.1063 | 0.9288 |
| 0.50 | random | 300 | 32.82 | 0.5629 | -0.0439 | 0.1096 | 0.9038 |
| 0.50 | attention | 300 | 32.82 | 0.4583 | -0.0118 | 0.1046 | 0.8979 |
| 0.50 | gradient | 300 | 32.82 | 0.4303 | -0.0348 | 0.1054 | 0.8942 |
| 0.50 | loo | 300 | 32.82 | 0.3586 | -0.0791 | 0.0942 | 0.9196 |

### Teacher Retained-Mass Check

| Retention | Teacher | Count | Teacher Retained Mass | Prefix Retained Mass | Beats Prefix Rate |
|---:|---|---:|---:|---:|---:|
| 0.25 | attention | 300 | 21.3115 | 6.5726 | 1.0000 |
| 0.25 | gradient | 300 | 19.0167 | 7.8948 | 1.0000 |
| 0.25 | loo | 300 | 16.9965 | 8.0198 | 0.9667 |
| 0.50 | attention | 300 | 26.4423 | 13.3967 | 1.0000 |
| 0.50 | gradient | 300 | 25.1171 | 14.3809 | 1.0000 |
| 0.50 | loo | 300 | 25.1658 | 15.5263 | 0.9767 |

### Interpretation

- `full_origin` is the original LLaDA reference with no ablation.
- Among teacher keep sets, LOO is best by KL at both retentions and best by argmax flip at r=0.50.
- Gradient improves over attention by KL at both retentions.
- Attention has the highest teacher retained-mass, but that did not translate to the best full-origin preservation in this ablation metric.

### Caveats

- This is not end-to-end generation accuracy.
- This does not evaluate a trained student MLP.
- This does not measure production KV-cache memory or throughput.
- GPU 0 and GPU 2 were visible in `nvidia-smi`, but PyTorch CUDA lazy init failed for `CUDA_VISIBLE_DEVICES=0` and `2` in this session. The successful model-backed jobs used GPU 1.
- Existing old `/workspace/dllm/runs/EXP-20260617-300-teachers` gradient/LOO labels remain old scaffold artifacts; this experiment used the new run root above.

### Reproduction

```bash
cd /workspace/dllm/d_future
sh experiments/EXP-20260618-real-teacher-300-eval/run.sh
```

### Artifacts

- Labels: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval/labels_attention`, `labels_gradient`, `labels_loo`
- Ablation JSON: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval/eval_ablation.json`
- Teacher retained-mass JSON: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval/eval_teacher_*.json`
- Logs: `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval/logs`
