#!/usr/bin/env bash
# Sanity gate: can full-cache LLaDA-8B-Base solve 4k RULER NIAH-single at all?
# If needle_recall is not high here, there is no measurable ceiling and the diagnostic
# is meaningless — drop to --ctx 2048 and retry, then stop if 2k also fails.
set -euo pipefail

ROOT=/workspace/dllm
REPO=$ROOT/d_future
EXP=$REPO/experiments/EXP-20260714-ruler-niah-prompt-eviction
RUN_ROOT=$ROOT/runs/EXP-20260714-ruler-niah-prompt-eviction
PYTHON_BIN=/opt/conda/envs/dllm/bin/python
MODEL_PATH=$(ls -d /root/.cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/*/ | head -1)

CTX=${CTX:-4096}
N=${N:-50}
DATA=$REPO/tasks/ruler_niah/data/niah_${CTX}_${N}.jsonl

# GPU 2 only (hard constraint for this box).
export CUDA_VISIBLE_DEVICES=2
export HYDRA_FULL_ERROR=1
export PYTHONPATH=$REPO/src
export LLADA_BASE_PATH=$MODEL_PATH

cd "$REPO"
mkdir -p "$RUN_ROOT/logs"

# 1. (Re)generate data if missing for this ctx/N.
if [[ ! -f "$DATA" ]]; then
  echo "[sanity] generating $DATA"
  "$PYTHON_BIN" tasks/ruler_niah/gen_niah.py \
    --model-path "$MODEL_PATH" --ctx "$CTX" --num-samples "$N" --seed 0
fi
# Point the task yaml at the ctx being tested.
"$PYTHON_BIN" - "$DATA" <<'PY'
import re, sys, pathlib
data = sys.argv[1]
y = pathlib.Path("tasks/ruler_niah/ruler_niah.yaml")
t = y.read_text()
t = re.sub(r"(test: ).*", r"\1" + data, t)
y.write_text(t)
print("[sanity] task points at", data)
PY

# 2. Full-cache reference run (no eviction).
"$PYTHON_BIN" eval.py \
  dataset.name=ruler_niah \
  dataset.size=$N \
  dataset.batch_size=1 \
  batch_size=1 \
  seed=42 \
  generation=vanilla \
  model=llada-base \
  hydra.run.dir="$RUN_ROOT/full_ctx${CTX}" \
  2>&1 | tee "$RUN_ROOT/logs/full_ctx${CTX}.log"

echo "[sanity] results: $RUN_ROOT/full_ctx${CTX}/results.json"
"$PYTHON_BIN" "$EXP/analyze.py" --run-root "$RUN_ROOT" || true
