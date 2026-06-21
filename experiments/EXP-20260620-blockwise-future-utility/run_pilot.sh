#!/bin/sh
set -eu

DRY_RUN=0
PROMPTS=300
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
MAX_NEW_TOKENS=128
BLOCK_LENGTH=32
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_pilot.sh [--dry-run] --prompts 300|600|1200 --out-root PATH

Options:
  --dry-run              Print commands without executing them.
  --prompts N            Prompt count placeholder: 300, 600, or 1200.
  --dataset PATH         JSONL dataset path. Default: ../data/gsm8k/test.jsonl
  --out-root PATH        Fresh output root for a real run.
  --max-new-tokens N     Generated token budget. Default: 128
  --block-length N       Block length. Default: 32
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --prompts)
      PROMPTS="${2:?missing value for --prompts}"
      shift 2
      ;;
    --dataset)
      DATASET="${2:?missing value for --dataset}"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="${2:?missing value for --out-root}"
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

case "$PROMPTS" in
  300|600|1200)
    ;;
  *)
    echo "unsupported --prompts value: $PROMPTS" >&2
    exit 2
    ;;
esac

if [ "$DRY_RUN" -eq 1 ] && [ -z "$OUT_ROOT" ]; then
  OUT_ROOT="experiments/EXP-20260620-blockwise-future-utility/runs/pilot-$PROMPTS-DRY-RUN"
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
  if [ ! -f "$DATASET" ]; then
    echo "missing dataset: $DATASET" >&2
    exit 2
  fi
  mkdir -p "$OUT_ROOT"
fi

TRACE_DIR="$OUT_ROOT/trace"

run_cmd() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '+ %s\n' "$*"
  else
    "$@"
  fi
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN=1"
fi

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli collect-trace \
  --backend llada \
  --model-path ../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base \
  --model-name LLaDA-8B-Base \
  --device cuda:0 \
  --dtype bfloat16 \
  --attention-impl eager \
  --dataset "$DATASET" \
  --limit "$PROMPTS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$BLOCK_LENGTH" \
  --out "$TRACE_DIR"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "# LLaDA attention/gradient/LOO label extraction requires trace replay payloads; collect-trace currently blocks before writing unusable eager-attention traces."
fi
