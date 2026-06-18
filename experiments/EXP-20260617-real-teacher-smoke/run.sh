#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

PYTHON_BIN=${PYTHON_BIN:-/opt/conda/envs/d2cache/bin/python}
HF_HOME=${HF_HOME:-/workspace/dllm/.hf_cache}
PYTHONPATH=${PYTHONPATH:-src}
PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE:-1}
FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE=${FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE:-1}
export HF_HOME PYTHONPATH PYTHONDONTWRITEBYTECODE FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE

EXP_DIR=experiments/EXP-20260617-real-teacher-smoke
RECORDS=${RECORDS:-$EXP_DIR/oracle_10}
ATTENTION_OUT=${ATTENTION_OUT:-$EXP_DIR/labels_attention}
GRADIENT_OUT=${GRADIENT_OUT:-$EXP_DIR/labels_gradient_real}
LOO_OUT=${LOO_OUT:-$EXP_DIR/labels_loo_real}
LOO_GROUP_SIZE=${LOO_GROUP_SIZE:-8}
RETENTION=${RETENTION:-0.50}

GPU_ATTENTION=${GPU_ATTENTION:-0}
GPU_GRADIENT=${GPU_GRADIENT:-0}
GPU_LOO=${GPU_LOO:-0}

if [ ! -d "$RECORDS" ]; then
  echo "missing oracle records directory: $RECORDS" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=$GPU_ATTENTION "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher attention \
  --records "$RECORDS" \
  --out "$ATTENTION_OUT"

CUDA_VISIBLE_DEVICES=$GPU_GRADIENT "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher gradient \
  --records "$RECORDS" \
  --out "$GRADIENT_OUT"

CUDA_VISIBLE_DEVICES=$GPU_LOO "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher loo \
  --records "$RECORDS" \
  --out "$LOO_OUT" \
  --loo-group-size "$LOO_GROUP_SIZE"

ln -sfn labels_gradient_real "$EXP_DIR/labels_gradient"
ln -sfn labels_loo_real "$EXP_DIR/labels_loo"

"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$ATTENTION_OUT" \
  --retention "$RETENTION"
"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$GRADIENT_OUT" \
  --retention "$RETENTION"
"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$LOO_OUT" \
  --retention "$RETENTION"
