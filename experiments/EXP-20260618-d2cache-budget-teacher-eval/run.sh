#!/usr/bin/env bash
set -euo pipefail

cd /workspace/dllm/d_future

export PYTHONPATH=src
export HF_HOME=/workspace/dllm/.hf_cache
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

RUN_ROOT=/workspace/dllm/runs/EXP-20260618-d2cache-budget-teacher-eval
LABELS_ROOT=/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval
MODEL_PATH=/workspace/dllm/.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/0f2787f2d87eac5eed8a087d5ecd24277e6255b2

mkdir -p "${RUN_ROOT}"

/opt/conda/envs/d2cache/bin/python -m future_utility.eval_budget_ablation_cli \
  --labels-root "${LABELS_ROOT}" \
  --model-path "${MODEL_PATH}" \
  --model-name LLaDA-8B-Base \
  --device cuda \
  --dtype bfloat16 \
  --limit "${LIMIT:-300}" \
  --keep-count 32 \
  --layer-policy mean \
  --out "${RUN_ROOT}/eval_budget_keep32_limit${LIMIT:-300}.json"
