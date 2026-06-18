#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."
RUN_ROOT=${RUN_ROOT:-/workspace/dllm/runs/EXP-20260617-300-teachers-rerun}
RUNS_ROOT=/workspace/dllm/runs
PROTECTED_RUN_ROOT=/workspace/dllm/runs/EXP-20260617-300-teachers
PY=/opt/conda/envs/d2cache/bin/python
export HF_HOME=/workspace/dllm/.hf_cache
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src
export FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE=${FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE:-1}

if [ -z "$RUN_ROOT" ]; then
  echo "refusing to delete empty RUN_ROOT" >&2
  exit 1
fi

case "$RUN_ROOT" in
  ..|../*|*/..|*/../*)
    echo "refusing to delete RUN_ROOT containing traversal: $RUN_ROOT" >&2
    exit 1
    ;;
esac

RUNS_ROOT_CANON=$(realpath -m -- "$RUNS_ROOT")
RUNS_ROOT_LEXICAL=$(realpath -ms -- "$RUNS_ROOT")
if [ "$RUNS_ROOT_CANON" != "$RUNS_ROOT_LEXICAL" ]; then
  echo "refusing to delete through symlinked runs root: $RUNS_ROOT -> $RUNS_ROOT_CANON" >&2
  exit 1
fi

RUN_ROOT_CANON=$(realpath -m -- "$RUN_ROOT")
RUN_ROOT_LEXICAL=$(realpath -ms -- "$RUN_ROOT")
if [ "$RUN_ROOT_CANON" != "$RUN_ROOT_LEXICAL" ]; then
  echo "refusing to delete RUN_ROOT containing symlink component: $RUN_ROOT -> $RUN_ROOT_CANON" >&2
  exit 1
fi

PROTECTED_RUN_ROOT_CANON=$(realpath -m -- "$PROTECTED_RUN_ROOT")
if [ "$RUN_ROOT_CANON" = "$RUNS_ROOT_CANON" ]; then
  echo "refusing to delete runs root: $RUNS_ROOT_CANON" >&2
  exit 1
fi
case "$RUN_ROOT_CANON" in
  "$PROTECTED_RUN_ROOT_CANON"|"$PROTECTED_RUN_ROOT_CANON"/*)
    echo "refusing to delete protected run root: $PROTECTED_RUN_ROOT_CANON" >&2
    exit 1
    ;;
esac
case "$RUN_ROOT_CANON" in
  "$RUNS_ROOT_CANON"/*) ;;
  *)
    echo "refusing to delete RUN_ROOT outside $RUNS_ROOT_CANON: $RUN_ROOT_CANON" >&2
    exit 1
    ;;
esac

RUN_ROOT=$RUN_ROOT_CANON
if [ "${RUN_ROOT_GUARD_ONLY:-0}" = "1" ]; then
  echo "RUN_ROOT guard OK: $RUN_ROOT"
  exit 0
fi

rm -rf "$RUN_ROOT"
mkdir -p "$RUN_ROOT/shards" "$RUN_ROOT/oracle" "$RUN_ROOT/logs"
split -n l/3 -d --additional-suffix=.jsonl ../data/gsm8k/subsets/train_representative_300_seed42.jsonl "$RUN_ROOT/shards/shard_"
CUDA_VISIBLE_DEVICES=0 "$PY" -m future_utility.oracle_cli collect-oracle --backend llada --model-path GSAI-ML/LLaDA-8B-Base --model-name LLaDA-8B-Base --dataset "$RUN_ROOT/shards/shard_00.jsonl" --limit 98 --sampling-strategy first --max-decode-tokens 8 --num-layers 32 --out "$RUN_ROOT/oracle" > "$RUN_ROOT/logs/oracle_shard_00.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -m future_utility.oracle_cli collect-oracle --backend llada --model-path GSAI-ML/LLaDA-8B-Base --model-name LLaDA-8B-Base --dataset "$RUN_ROOT/shards/shard_01.jsonl" --limit 104 --sampling-strategy first --max-decode-tokens 8 --num-layers 32 --out "$RUN_ROOT/oracle" > "$RUN_ROOT/logs/oracle_shard_01.log" 2>&1 &
PID1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -m future_utility.oracle_cli collect-oracle --backend llada --model-path GSAI-ML/LLaDA-8B-Base --model-name LLaDA-8B-Base --dataset "$RUN_ROOT/shards/shard_02.jsonl" --limit 98 --sampling-strategy first --max-decode-tokens 8 --num-layers 32 --out "$RUN_ROOT/oracle" > "$RUN_ROOT/logs/oracle_shard_02.log" 2>&1 &
PID2=$!
wait "$PID0"
wait "$PID1"
wait "$PID2"
CUDA_VISIBLE_DEVICES=0 "$PY" -m future_utility.oracle_cli label --teacher attention --records "$RUN_ROOT/oracle" --out "$RUN_ROOT/labels_attention" > "$RUN_ROOT/logs/teacher_attention.log" 2>&1 &
TPID0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -m future_utility.oracle_cli label --teacher gradient --records "$RUN_ROOT/oracle" --out "$RUN_ROOT/labels_gradient" > "$RUN_ROOT/logs/teacher_gradient.log" 2>&1 &
TPID1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -m future_utility.oracle_cli label --teacher loo --records "$RUN_ROOT/oracle" --out "$RUN_ROOT/labels_loo" > "$RUN_ROOT/logs/teacher_loo.log" 2>&1 &
TPID2=$!
wait "$TPID0"
wait "$TPID1"
wait "$TPID2"
"$PY" -m future_utility.oracle_cli eval-teacher --records "$RUN_ROOT/labels_attention" --retention 0.25 > "$RUN_ROOT/eval_attention.json"
"$PY" -m future_utility.oracle_cli eval-teacher --records "$RUN_ROOT/labels_gradient" --retention 0.25 > "$RUN_ROOT/eval_gradient.json"
"$PY" -m future_utility.oracle_cli eval-teacher --records "$RUN_ROOT/labels_loo" --retention 0.25 > "$RUN_ROOT/eval_loo.json"
