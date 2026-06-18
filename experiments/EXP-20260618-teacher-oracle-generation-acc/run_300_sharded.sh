#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/dllm
REPO=$ROOT/d_future
PY=${PYTHON_BIN:-/opt/conda/envs/d2cache/bin/python}
EXP_ROOT=$ROOT/runs/EXP-20260618-teacher-oracle-generation-acc
MODEL_PATH=${MODEL_PATH:-$ROOT/.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/0f2787f2d87eac5eed8a087d5ecd24277e6255b2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
MAX_DECODE_TOKENS=${MAX_DECODE_TOKENS:-8}
LIMIT_ROOT=$EXP_ROOT/limit_300_sharded

export PYTHONPATH=src
export HF_HOME=$ROOT/.hf_cache
export PYTHONDONTWRITEBYTECODE=1
export FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE=1
export LIMIT_ROOT

cd "$REPO"
mkdir -p "$LIMIT_ROOT/logs"

for shard in 0 1 2; do
  (
    SHARD_ROOT=$LIMIT_ROOT/shard_$shard
    DATASET=$ROOT/runs/EXP-20260618-gsm8k-acc-300/data/test_representative_300_shard${shard}.jsonl
    mkdir -p "$SHARD_ROOT/logs"
    CUDA_VISIBLE_DEVICES=$shard "$PY" -m future_utility.oracle_cli collect-oracle \
      --backend llada \
      --model-path "$MODEL_PATH" \
      --model-name LLaDA-8B-Base \
      --dataset "$DATASET" \
      --limit 100 \
      --sampling-strategy first \
      --max-decode-tokens "$MAX_DECODE_TOKENS" \
      --num-layers 32 \
      --out "$SHARD_ROOT/oracle" \
      > "$SHARD_ROOT/logs/collect_oracle.log" 2>&1
    for teacher in attention gradient loo; do
      CUDA_VISIBLE_DEVICES=$shard "$PY" -m future_utility.oracle_cli label \
        --teacher "$teacher" \
        --records "$SHARD_ROOT/oracle" \
        --out "$SHARD_ROOT/labels_$teacher" \
        --loo-group-size 8 \
        > "$SHARD_ROOT/logs/label_$teacher.log" 2>&1
    done
  ) &
done
wait

for method in full_origin attention gradient loo; do
  for shard in 0 1 2; do
    (
      SHARD_ROOT=$LIMIT_ROOT/shard_$shard
      DATASET=$ROOT/runs/EXP-20260618-gsm8k-acc-300/data/test_representative_300_shard${shard}.jsonl
      LABEL_ARGS=()
      if [ "$method" != "full_origin" ]; then
        LABEL_ARGS=(--labels-dir "$SHARD_ROOT/labels_$method")
      fi
      CUDA_VISIBLE_DEVICES=$shard "$PY" -m future_utility.eval_teacher_oracle_generation_cli \
        --dataset "$DATASET" \
        --model-path "$MODEL_PATH" \
        --model-name LLaDA-8B-Base \
        --method "$method" \
        "${LABEL_ARGS[@]}" \
        --limit 100 \
        --keep-count 32 \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --block-length "$MAX_NEW_TOKENS" \
        --out "$SHARD_ROOT/${method}_summary.json" \
        --out-samples "$SHARD_ROOT/${method}_samples.jsonl" \
        > "$SHARD_ROOT/logs/eval_$method.log" 2>&1
    ) &
  done
  wait
done

"$PY" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["LIMIT_ROOT"])
rows = []
for method in ["full_origin", "attention", "gradient", "loo"]:
    shards = [json.loads((root / f"shard_{idx}" / f"{method}_summary.json").read_text()) for idx in range(3)]
    total = sum(item["samples"] for item in shards)
    rows.append(
        {
            "method": method,
            "samples": total,
            "flexible_exact_match": sum(item["flexible_exact_match"] * item["samples"] for item in shards) / total,
            "strict_exact_match": sum(item["strict_exact_match"] * item["samples"] for item in shards) / total,
            "avg_kept_prompt_tokens": sum(item["avg_kept_prompt_tokens"] * item["samples"] for item in shards) / total,
            "avg_prompt_tokens": sum(item["avg_prompt_tokens"] * item["samples"] for item in shards) / total,
        }
    )
(root / "summary_all.json").write_text(json.dumps(rows, indent=2, sort_keys=True))
print(json.dumps(rows, indent=2, sort_keys=True))
PY
