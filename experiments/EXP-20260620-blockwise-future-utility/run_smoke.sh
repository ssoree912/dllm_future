#!/bin/sh
set -eu

DRY_RUN=0
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
LIMIT=1
MAX_NEW_TOKENS=16
BLOCK_LENGTH=8
RETENTION="0.50"
STEPS=80
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_smoke.sh [--dry-run] --out-root PATH [options]

Options:
  --dry-run              Print commands without executing them.
  --dataset PATH         JSONL dataset path. Default: ../data/gsm8k/test.jsonl
  --out-root PATH        Fresh output root for a real run.
  --limit N              Prompt count. Default: 1
  --max-new-tokens N     Generated token budget. Default: 16
  --block-length N       Block length. Default: 8
  --retention FLOAT      Retention value for eval. Default: 0.50
  --steps N              Student train steps. Default: 80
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
    --retention)
      RETENTION="${2:?missing value for --retention}"
      shift 2
      ;;
    --steps)
      STEPS="${2:?missing value for --steps}"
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
  OUT_ROOT="experiments/EXP-20260620-blockwise-future-utility/runs/DRY-RUN"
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
LABEL_ROOT="$OUT_ROOT/labels"
ATTENTION_LABEL_DIR="$LABEL_ROOT/future-attention"
GRADIENT_LABEL_DIR="$LABEL_ROOT/gradient"
LOO_LABEL_DIR="$LABEL_ROOT/loo"
STUDENT_FEATURE_DIR="$OUT_ROOT/student-features/future-attention"
EVAL_PATH="$OUT_ROOT/gates/gate-1-signal-quality.json"
STUDENT_DIR="$OUT_ROOT/student"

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
  --backend synthetic \
  --dataset "$DATASET" \
  --limit "$LIMIT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$BLOCK_LENGTH" \
  --out "$TRACE_DIR"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher future-attention \
  --records "$TRACE_DIR" \
  --out "$ATTENTION_LABEL_DIR"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher gradient \
  --records "$TRACE_DIR" \
  --out "$GRADIENT_LABEL_DIR"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher loo \
  --records "$TRACE_DIR" \
  --out "$LOO_LABEL_DIR"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli eval-signals \
  --records "$TRACE_DIR" \
  --labels-root "$LABEL_ROOT" \
  --retention "$RETENTION" \
  --out "$EVAL_PATH"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli build-student-features \
  --labels "$ATTENTION_LABEL_DIR" \
  --out "$STUDENT_FEATURE_DIR" \
  --source synthetic-smoke

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli train-student \
  --labels "$STUDENT_FEATURE_DIR" \
  --out "$STUDENT_DIR" \
  --steps "$STEPS" \
  --device cpu

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli eval-student \
  --checkpoint "$STUDENT_DIR" \
  --labels "$STUDENT_FEATURE_DIR" \
  --retention "$RETENTION"
