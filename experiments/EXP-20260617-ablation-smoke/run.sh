#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."
RUN_ROOT=/workspace/dllm/runs/EXP-20260617-ablation-smoke
PY=/opt/conda/envs/d2cache/bin/python
export HF_HOME=/workspace/dllm/.hf_cache
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src
rm -rf "$RUN_ROOT"
mkdir -p "$RUN_ROOT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" -m future_utility.oracle_cli eval-ablation \
  --labels-root /workspace/dllm/runs/EXP-20260617-300-teachers \
  --model-path GSAI-ML/LLaDA-8B-Base \
  --model-name LLaDA-8B-Base \
  --device cuda \
  --dtype bfloat16 \
  --limit "${LIMIT:-10}" \
  --retention 0.25 \
  --retention 0.50 \
  > "$RUN_ROOT/ablation_metrics.json"
cat "$RUN_ROOT/ablation_metrics.json"
