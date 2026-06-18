#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/dllm
REPO=$ROOT/d_future
PY=${PYTHON_BIN:-/opt/conda/envs/d2cache/bin/python}
EXP_ROOT=$ROOT/runs/EXP-20260618-teacher-oracle-generation-acc
LIMIT=${LIMIT:-3}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
MAX_DECODE_TOKENS=${MAX_DECODE_TOKENS:-8}
GPU=${GPU:-1}
MODEL_PATH=${MODEL_PATH:-$ROOT/.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/0f2787f2d87eac5eed8a087d5ecd24277e6255b2}
DATASET=$EXP_ROOT/data/test_representative_300.jsonl
LIMIT_ROOT=$EXP_ROOT/limit_${LIMIT}

export PYTHONPATH=src
export HF_HOME=$ROOT/.hf_cache
export PYTHONDONTWRITEBYTECODE=1
export FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE=1
export LIMIT_ROOT

cd "$REPO"
mkdir -p "$EXP_ROOT/data" "$LIMIT_ROOT/logs"
cat \
  "$ROOT/runs/EXP-20260618-gsm8k-acc-300/data/test_representative_300_shard0.jsonl" \
  "$ROOT/runs/EXP-20260618-gsm8k-acc-300/data/test_representative_300_shard1.jsonl" \
  "$ROOT/runs/EXP-20260618-gsm8k-acc-300/data/test_representative_300_shard2.jsonl" \
  > "$DATASET"

CUDA_VISIBLE_DEVICES=$GPU "$PY" -m future_utility.oracle_cli collect-oracle \
  --backend llada \
  --model-path "$MODEL_PATH" \
  --model-name LLaDA-8B-Base \
  --dataset "$DATASET" \
  --limit "$LIMIT" \
  --sampling-strategy first \
  --max-decode-tokens "$MAX_DECODE_TOKENS" \
  --num-layers 32 \
  --out "$LIMIT_ROOT/oracle" \
  > "$LIMIT_ROOT/logs/collect_oracle.log" 2>&1

for teacher in attention gradient loo; do
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m future_utility.oracle_cli label \
    --teacher "$teacher" \
    --records "$LIMIT_ROOT/oracle" \
    --out "$LIMIT_ROOT/labels_$teacher" \
    --loo-group-size 8 \
    > "$LIMIT_ROOT/logs/label_$teacher.log" 2>&1
done

CUDA_VISIBLE_DEVICES=$GPU "$PY" -m future_utility.eval_teacher_oracle_generation_cli \
  --dataset "$DATASET" \
  --model-path "$MODEL_PATH" \
  --model-name LLaDA-8B-Base \
  --method full_origin \
  --limit "$LIMIT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$MAX_NEW_TOKENS" \
  --out "$LIMIT_ROOT/full_origin_summary.json" \
  --out-samples "$LIMIT_ROOT/full_origin_samples.jsonl"

for teacher in attention gradient loo; do
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m future_utility.eval_teacher_oracle_generation_cli \
    --dataset "$DATASET" \
    --model-path "$MODEL_PATH" \
    --model-name LLaDA-8B-Base \
    --method "$teacher" \
    --labels-dir "$LIMIT_ROOT/labels_$teacher" \
    --limit "$LIMIT" \
    --keep-count 32 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --block-length "$MAX_NEW_TOKENS" \
    --out "$LIMIT_ROOT/${teacher}_summary.json" \
    --out-samples "$LIMIT_ROOT/${teacher}_samples.jsonl"
done

"$PY" - <<'PY'
import json
import os
from pathlib import Path

limit_root = Path(os.environ["LIMIT_ROOT"])
rows = []
for method in ["full_origin", "attention", "gradient", "loo"]:
    rows.append(json.loads((limit_root / f"{method}_summary.json").read_text()))
(limit_root / "summary_all.json").write_text(json.dumps(rows, indent=2, sort_keys=True))
print(json.dumps(rows, indent=2, sort_keys=True))
PY
