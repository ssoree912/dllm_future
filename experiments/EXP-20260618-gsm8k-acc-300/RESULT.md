## Experiment Result

**ID**: EXP-20260618-gsm8k-acc-300
**Completed**: 2026-06-18
**Actual Runtime**: 2h14m wall-clock for the slowest 100-sample shard

---

### 결과 요약
| Method | Dataset | Samples | Metric | Value |
|---|---|---:|---|---:|
| LLaDA-8B-Base vanilla full origin | GSM8K representative test 300 | 300 | exact_match,flexible-extract | 0.7067 |
| LLaDA-8B-Base vanilla full origin | GSM8K representative test 300 | 300 | exact_match,strict-match | 0.6967 |

### Shard Breakdown
| Shard | Samples | Flexible EM | Strict EM | Total Time (s) | Peak Memory (GB) |
|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 0.68 | 0.67 | 7233.31 | 15.98 |
| 1 | 100 | 0.69 | 0.68 | 8044.36 | 15.98 |
| 2 | 100 | 0.75 | 0.74 | 7145.70 | 15.99 |

Aggregate:
- Samples: 300
- Mean throughput across shards: 2.215 tokens/sec
- Mean latency across shards: 74.745 sec/sample
- Max peak memory: 15.991 GB

### 가설 검증
- [x] 가설이 맞았다
- [ ] 가설이 틀렸다
- [ ] 불확실

The `/opt/conda/envs/d2cache` environment sees CUDA and successfully ran full LLaDA generation through `lm_eval`.

### 예상과 달랐던 점
The default `python` is CPU-only PyTorch (`2.7.1+cpu`), so CUDA is only visible when using conda envs such as `d2cache` or `llada`.

`accelerate launch --num_processes 3` failed in this lm_eval stack with `TypeError: 'int' object is not iterable`, so the 300 examples were split into three 100-sample JSONL shards and run as independent single-GPU jobs.

### 결론
The 300-sample full-origin vanilla LLaDA baseline is now measured: flexible EM is 70.67%, strict EM is 69.67%.

### Caveats
- This is full-origin vanilla generation accuracy, not d2Cache accuracy.
- This is not teacher end-to-end eviction accuracy. The attention/gradient/LOO teacher keep sets are currently validated through masked-input logit ablation, but they are not yet wired into the `eval.py` generation/cache path.
- The custom shard task names are not recognized by `configs/gen_args.py`, so `generation.max_new_tokens=256` and `generation.block_length=256` were explicitly overridden.

### Related Teacher Ablation
Existing 300-sample teacher ablation artifact:
- `/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval/eval_ablation.json`

At retention 0.50, lower KL is better:
| Method | KL full→ablated | Argmax Flip Rate |
|---|---:|---:|
| attention | 0.4583 | 0.1046 |
| gradient | 0.4303 | 0.1054 |
| loo | 0.3586 | 0.0942 |

### 재현 커맨드
```bash
cd /workspace/dllm/d_future
./experiments/EXP-20260618-gsm8k-acc-300/run.sh
```

### 체크포인트 / 아티팩트 위치
- Aggregate: `/workspace/dllm/runs/EXP-20260618-gsm8k-acc-300/origin_300_aggregate.json`
- Shard results:
  - `/workspace/dllm/runs/EXP-20260618-gsm8k-acc-300/origin_shard0/results.json`
  - `/workspace/dllm/runs/EXP-20260618-gsm8k-acc-300/origin_shard1/results.json`
  - `/workspace/dllm/runs/EXP-20260618-gsm8k-acc-300/origin_shard2/results.json`
- Logs: `/workspace/dllm/runs/EXP-20260618-gsm8k-acc-300/logs/`
