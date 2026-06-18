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

SOURCE_ORACLE=${SOURCE_ORACLE:-/workspace/dllm/runs/EXP-20260617-300-teachers/oracle}
OUT_ROOT=${OUT_ROOT:-/workspace/dllm/runs/EXP-20260617-real-teacher-300}
LOO_GROUP_SIZE=${LOO_GROUP_SIZE:-8}
RETENTION=${RETENTION:-0.25}

GPU_ATTENTION=${GPU_ATTENTION:-0}
GPU_GRADIENT=${GPU_GRADIENT:-1}
GPU_LOO=${GPU_LOO:-2}

if [ ! -d "$SOURCE_ORACLE" ]; then
  echo "missing source oracle directory: $SOURCE_ORACLE" >&2
  exit 1
fi

mkdir -p "$OUT_ROOT"

CUDA_VISIBLE_DEVICES=$GPU_ATTENTION "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher attention \
  --records "$SOURCE_ORACLE" \
  --out "$OUT_ROOT/labels_attention"

CUDA_VISIBLE_DEVICES=$GPU_GRADIENT "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher gradient \
  --records "$SOURCE_ORACLE" \
  --out "$OUT_ROOT/labels_gradient"

CUDA_VISIBLE_DEVICES=$GPU_LOO "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher loo \
  --records "$SOURCE_ORACLE" \
  --out "$OUT_ROOT/labels_loo" \
  --loo-group-size "$LOO_GROUP_SIZE"

"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$OUT_ROOT/labels_attention" \
  --retention "$RETENTION"
"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$OUT_ROOT/labels_gradient" \
  --retention "$RETENTION"
"$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
  --records "$OUT_ROOT/labels_loo" \
  --retention "$RETENTION"
