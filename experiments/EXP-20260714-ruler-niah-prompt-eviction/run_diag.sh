#!/usr/bin/env bash
# Diagnostic sweep: policy x keep_ratio on 4k RULER NIAH-single.
# Decision metric = (oracle_needle - attention) gap in needle_recall / exact_match.
#   gap large  -> prompt-KV eviction has headroom a learned scorer could capture -> proceed.
#   gap ~ 0    -> the attention heuristic already finds the needle -> direction is dead.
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
META=$REPO/tasks/ruler_niah/data/niah_${CTX}_${N}.meta.json

# GPU 2 only.
export CUDA_VISIBLE_DEVICES=2
export HYDRA_FULL_ERROR=1
export PYTHONPATH=$REPO/src
export LLADA_BASE_PATH=$MODEL_PATH
export NIAH_MARKER_META=$META  # consumed by cache.marker_meta for oracle_needle

cd "$REPO"
mkdir -p "$RUN_ROOT/logs"

POLICIES=(recency attention oracle_needle)
RATIOS=(0.1 0.25 0.5)

for policy in "${POLICIES[@]}"; do
  for r in "${RATIOS[@]}"; do
    cell="${policy}_r${r}"
    echo "[diag] === $cell ==="
    "$PYTHON_BIN" eval.py \
      dataset.name=ruler_niah \
      dataset.size=$N \
      dataset.batch_size=1 \
      batch_size=1 \
      seed=42 \
      generation=vanilla \
      model=llada-base \
      cache=prompt_eviction_cache \
      cache.policy=$policy \
      cache.keep_ratio=$r \
      cache.sink_tokens=4 \
      hydra.run.dir="$RUN_ROOT/$cell" \
      2>&1 | tee "$RUN_ROOT/logs/$cell.log"
  done
done

echo "[diag] sweep complete; analyzing"
"$PYTHON_BIN" "$EXP/analyze.py" --run-root "$RUN_ROOT"
