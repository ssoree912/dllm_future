## Experiment Result

**ID**: EXP-20260618-teacher-oracle-generation-acc
**Completed**: 2026-06-18
**Actual Runtime**: about 10 minutes for the 10-sample full-length smoke on one RTX 4090

---

### 결과 요약

This is the first actual generation accuracy check for teacher top-32 prompt-key masking. It uses the same 10 representative GSM8K test rows for all methods.

| Method | Dataset | Metric | Value | vs Baseline |
|--------|---------|--------|-------|-------------|
| full_origin | GSM8K representative test first 10 | flexible exact match | 0.3000 | baseline |
| attention top-32 | same 10 rows | flexible exact match | 0.1000 | -0.2000 |
| gradient top-32 | same 10 rows | flexible exact match | 0.0000 | -0.3000 |
| loo top-32 | same 10 rows | flexible exact match | 0.1000 | -0.2000 |

Strict exact match is 0.0 for all methods because the direct generations generally do not emit the `#### answer` GSM8K strict format.

### 가설 검증

- [ ] 가설이 맞았다
- [x] 가설이 틀렸다
- [ ] 불확실 (이유: )

The actual generation smoke does not support the earlier logit-proxy optimism. Top-32 prompt-key masking is much harsher than the teacher-forced logit ablation proxy suggested.

### 예상과 달랐던 점

LOO was best in the proxy metric, but tied attention at 0.10 flexible EM in the same-sample 10-row generation run. Gradient was worst at 0.00.

### 결론

The code path now measures the thing the proxy did not: actual generated GSM8K answers after teacher top-32 prompt-key masking. On this smoke, the oracle masks degrade accuracy sharply, so the next investigation should focus on whether the eviction implementation is too strict, the teacher labels should preserve more prompt context, or the offline teacher should be generated from the model's full-cache answer rather than teacher-forced gold tokens.

### 다음 실험 제안

Run the sharded 300-row script after deciding whether the intended protocol is zero-shot direct generation or lm-eval 5-shot generation. The current smoke is zero-shot direct generation to keep oracle labels and generated prompts exactly aligned.

### 재현 커맨드

```bash
cd /workspace/dllm/d_future
LIMIT=10 MAX_NEW_TOKENS=256 GPU=1 \
  ./experiments/EXP-20260618-teacher-oracle-generation-acc/run.sh
```

Full 300-row sharded command:

```bash
cd /workspace/dllm/d_future
./experiments/EXP-20260618-teacher-oracle-generation-acc/run_300_sharded.sh
```

### 체크포인트 / 아티팩트 위치

- 10-row aggregate: `/workspace/dllm/runs/EXP-20260618-teacher-oracle-generation-acc/limit_10/summary_all.json`
- 10-row predictions: `/workspace/dllm/runs/EXP-20260618-teacher-oracle-generation-acc/limit_10/*_samples.jsonl`
- 10-row oracle labels: `/workspace/dllm/runs/EXP-20260618-teacher-oracle-generation-acc/limit_10/labels_attention`, `labels_gradient`, `labels_loo`
- Full 300 script: `experiments/EXP-20260618-teacher-oracle-generation-acc/run_300_sharded.sh`
