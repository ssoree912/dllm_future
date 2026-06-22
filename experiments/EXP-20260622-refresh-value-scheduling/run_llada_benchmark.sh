#!/bin/sh
set -eu

DRY_RUN=0
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
MODEL_CACHE="../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base"
MODEL_NAME="LLaDA-8B-Base"
DEVICE="${DLLM_DEVICE:-cuda:1}"
DTYPE="bfloat16"
ATTENTION_IMPL="eager"
LIMIT=1
MAX_NEW_TOKENS=128
BLOCK_LENGTH=32
POLICIES="origin dllm-cache-local refresh-value-online d2cache-local"
TRACE=""
D2CACHE_RESULTS=""
BUDGET=4
PERIOD=16
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_llada_benchmark.sh --out-root PATH [options]

Options:
  --dry-run              Print commands without executing them.
  --dataset PATH         JSONL dataset path. Default: ../data/gsm8k/test.jsonl
  --out-root PATH        Fresh output root for a real run.
  --model-cache PATH     Local LLaDA model cache path.
  --device DEVICE        Torch device. Default: ${DLLM_DEVICE:-cuda:1}
  --dtype DTYPE          Torch dtype. Default: bfloat16
  --attention-impl IMPL  Attention implementation. Default: eager
  --limit N              Sample count. Default: 1
  --max-new-tokens N     Generated token budget. Default: 128
  --block-length N       Block length. Default: 32
  --policies LIST        Quoted policy list. Default: origin dllm-cache-local refresh-value-online d2cache-local
  --trace PATH           Optional Stage-B trace for scheduler-only policy stats.
  --d2cache-results PATH Optional official d2Cache eval.py results.json.
  --budget N             Candidate refresh budget. Default: 4
  --period N             Full refresh period. Default: 16
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --dataset)
      DATASET="${2:?missing value for --dataset}"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="${2:?missing value for --out-root}"
      shift 2
      ;;
    --model-cache)
      MODEL_CACHE="${2:?missing value for --model-cache}"
      shift 2
      ;;
    --device)
      DEVICE="${2:?missing value for --device}"
      shift 2
      ;;
    --dtype)
      DTYPE="${2:?missing value for --dtype}"
      shift 2
      ;;
    --attention-impl)
      ATTENTION_IMPL="${2:?missing value for --attention-impl}"
      shift 2
      ;;
    --limit)
      LIMIT="${2:?missing value for --limit}"
      shift 2
      ;;
    --max-new-tokens)
      MAX_NEW_TOKENS="${2:?missing value for --max-new-tokens}"
      shift 2
      ;;
    --block-length)
      BLOCK_LENGTH="${2:?missing value for --block-length}"
      shift 2
      ;;
    --policies)
      POLICIES="${2:?missing value for --policies}"
      shift 2
      ;;
    --trace)
      TRACE="${2:?missing value for --trace}"
      shift 2
      ;;
    --d2cache-results)
      D2CACHE_RESULTS="${2:?missing value for --d2cache-results}"
      shift 2
      ;;
    --budget)
      BUDGET="${2:?missing value for --budget}"
      shift 2
      ;;
    --period)
      PERIOD="${2:?missing value for --period}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$DRY_RUN" -eq 1 ] && [ -z "$OUT_ROOT" ]; then
  OUT_ROOT="experiments/EXP-20260622-refresh-value-scheduling/runs/llada-benchmark-DRY-RUN"
fi

if [ "$DRY_RUN" -eq 0 ]; then
  if [ -z "$OUT_ROOT" ]; then
    echo "unsafe run: --out-root is required without --dry-run" >&2
    exit 2
  fi
  if [ -e "$OUT_ROOT" ]; then
    echo "unsafe run: output root already exists: $OUT_ROOT" >&2
    exit 2
  fi
  mkdir -p "$OUT_ROOT"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stageb_cli benchmark-llada --dataset %s --out %s --model-path %s --model-name %s --device %s --dtype %s --attention-impl %s --limit %s --max-new-tokens %s --block-length %s --policies %s --budget %s --period %s' \
    "$PYTHON_BIN" "$DATASET" "$OUT_ROOT/llada_benchmark.json" "$MODEL_CACHE" "$MODEL_NAME" "$DEVICE" "$DTYPE" "$ATTENTION_IMPL" "$LIMIT" "$MAX_NEW_TOKENS" "$BLOCK_LENGTH" "$POLICIES" "$BUDGET" "$PERIOD"
  if [ -n "$TRACE" ]; then
    printf ' --trace %s' "$TRACE"
  fi
  if [ -n "$D2CACHE_RESULTS" ]; then
    printf ' --d2cache-results %s' "$D2CACHE_RESULTS"
  fi
  printf '\n'
else
  set -- env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli benchmark-llada \
    --dataset "$DATASET" \
    --out "$OUT_ROOT/llada_benchmark.json" \
    --model-path "$MODEL_CACHE" \
    --model-name "$MODEL_NAME" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --attention-impl "$ATTENTION_IMPL" \
    --limit "$LIMIT" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --block-length "$BLOCK_LENGTH" \
    --budget "$BUDGET" \
    --period "$PERIOD" \
    --policies $POLICIES
  if [ -n "$TRACE" ]; then
    set -- "$@" --trace "$TRACE"
  fi
  if [ -n "$D2CACHE_RESULTS" ]; then
    set -- "$@" --d2cache-results "$D2CACHE_RESULTS"
  fi
  "$@"
fi
