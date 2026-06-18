#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/dllm
REPO=$ROOT/d_future
RUN_ROOT=$ROOT/runs/EXP-20260618-gsm8k-acc-300
PYTHON_BIN=/opt/conda/envs/d2cache/bin/python
MODEL_PATH=$ROOT/.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/0f2787f2d87eac5eed8a087d5ecd24277e6255b2

COMMON_ENV=(
  HYDRA_FULL_ERROR=1
  PYTHONPATH=src
  HF_HOME=$ROOT/.hf_cache
  LLADA_BASE_PATH=$MODEL_PATH
)

COMMON_ARGS=(
  dataset.size=100
  dataset.batch_size=1
  batch_size=1
  seed=42
  generation=vanilla
  generation.max_new_tokens=256
  generation.block_length=256
  model=llada-base
)

cd "$REPO"
mkdir -p "$RUN_ROOT/logs"

for shard in 0 1 2; do
  gpu=$shard
  (
    export "${COMMON_ENV[@]}"
    export CUDA_VISIBLE_DEVICES=$gpu
    "$PYTHON_BIN" eval.py \
      dataset.name=gsm8k_test_representative_300_shard${shard} \
      "${COMMON_ARGS[@]}" \
      hydra.run.dir="$RUN_ROOT/origin_shard${shard}" \
      > "$RUN_ROOT/logs/origin_shard${shard}.log" 2>&1
  ) &
done

wait
