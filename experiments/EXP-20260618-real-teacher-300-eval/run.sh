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
RUN_ROOT=${RUN_ROOT:-/workspace/dllm/runs/EXP-20260618-real-teacher-300-eval}
LOO_GROUP_SIZE=${LOO_GROUP_SIZE:-8}
EVAL_DEVICE=${EVAL_DEVICE:-cuda:0}
EVAL_LIMIT=${EVAL_LIMIT:-300}
GPU_ATTENTION=${GPU_ATTENTION:-1}
GPU_GRADIENT=${GPU_GRADIENT:-1}
GPU_LOO=${GPU_LOO:-1}

if [ ! -d "$SOURCE_ORACLE" ]; then
  echo "missing source oracle directory: $SOURCE_ORACLE" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/logs"

CUDA_VISIBLE_DEVICES=$GPU_ATTENTION "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher attention \
  --records "$SOURCE_ORACLE" \
  --out "$RUN_ROOT/labels_attention" \
  > "$RUN_ROOT/logs/label_attention.log" 2>&1

CUDA_VISIBLE_DEVICES=$GPU_GRADIENT "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher gradient \
  --records "$SOURCE_ORACLE" \
  --out "$RUN_ROOT/labels_gradient" \
  > "$RUN_ROOT/logs/label_gradient.log" 2>&1

CUDA_VISIBLE_DEVICES=$GPU_LOO "$PYTHON_BIN" -m future_utility.oracle_cli label \
  --teacher loo \
  --records "$SOURCE_ORACLE" \
  --out "$RUN_ROOT/labels_loo" \
  --loo-group-size "$LOO_GROUP_SIZE" \
  > "$RUN_ROOT/logs/label_loo.log" 2>&1

for retention in 0.25 0.50; do
  "$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
    --records "$RUN_ROOT/labels_attention" \
    --retention "$retention" \
    > "$RUN_ROOT/eval_teacher_attention_r${retention}.json"
  "$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
    --records "$RUN_ROOT/labels_gradient" \
    --retention "$retention" \
    > "$RUN_ROOT/eval_teacher_gradient_r${retention}.json"
  "$PYTHON_BIN" -m future_utility.oracle_cli eval-teacher \
    --records "$RUN_ROOT/labels_loo" \
    --retention "$retention" \
    > "$RUN_ROOT/eval_teacher_loo_r${retention}.json"
done

CUDA_VISIBLE_DEVICES=$GPU_GRADIENT "$PYTHON_BIN" -m future_utility.oracle_cli eval-ablation \
  --labels-root "$RUN_ROOT" \
  --device "$EVAL_DEVICE" \
  --limit "$EVAL_LIMIT" \
  --retention 0.25 \
  --retention 0.50 \
  > "$RUN_ROOT/eval_ablation.json" \
  2> "$RUN_ROOT/logs/eval_ablation.stderr.log"

echo "run_root=$RUN_ROOT"
echo "eval_ablation=$RUN_ROOT/eval_ablation.json"
