#!/bin/sh
set -eu

DRY_RUN=0
PROMPTS=300
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
MAX_NEW_TOKENS=128
BLOCK_LENGTH=32
BUDGET=8
PERIOD=16
STEPS=240
DEVICE="${DLLM_DEVICE:-cuda:1}"
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"
EXP_DIR="experiments/EXP-20260622-refresh-value-scheduling"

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
  --budget N             Scheduler refresh budget. Default: 8
  --period N             Full-refresh period. Default: 16
  --steps N              Student train steps. Default: 240
  --device DEVICE        Student train device. Default: ${DLLM_DEVICE:-cuda:1}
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
    --budget)
      BUDGET="${2:?missing value for --budget}"
      shift 2
      ;;
    --period)
      PERIOD="${2:?missing value for --period}"
      shift 2
      ;;
    --steps)
      STEPS="${2:?missing value for --steps}"
      shift 2
      ;;
    --device)
      DEVICE="${2:?missing value for --device}"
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
  OUT_ROOT="$EXP_DIR/runs/pilot-$PROMPTS-DRY-RUN"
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
FINITE_DIR="$OUT_ROOT/task-4-labels"
GRADIENT_DIR="$OUT_ROOT/task-5-labels"
PROXY_DIR="$OUT_ROOT/task-6-labels"
TRAIN_LABELS_DIR="$OUT_ROOT/train-labels"
STUDENT_DIR="$OUT_ROOT/task-7-student"
SCHEDULER_JSON="$OUT_ROOT/scheduler/online-proxy.json"
EVAL_JSON="$OUT_ROOT/eval/e1-e5.json"
EXPORT_DIR="$OUT_ROOT/paper_exports"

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

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli collect-trace \
  --backend synthetic \
  --dataset "$DATASET" \
  --limit "$PROMPTS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$BLOCK_LENGTH" \
  --policies dense periodic random dllm-cache-local d2cache-local \
  --out "$TRACE_DIR"

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli label-finite --trace "$TRACE_DIR" --out "$FINITE_DIR"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli label-gradient --trace "$TRACE_DIR" --out "$GRADIENT_DIR"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli label-proxy --trace "$TRACE_DIR" --out "$PROXY_DIR"

run_cmd mkdir -p "$TRAIN_LABELS_DIR"
if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ cp %s/*.pt %s/\n' "$FINITE_DIR" "$TRAIN_LABELS_DIR"
  printf '+ cp %s/*.pt %s/\n' "$GRADIENT_DIR" "$TRAIN_LABELS_DIR"
else
  cp "$FINITE_DIR"/*.pt "$TRAIN_LABELS_DIR"/
  cp "$GRADIENT_DIR"/*.pt "$TRAIN_LABELS_DIR"/
fi

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli train-student \
  --labels "$TRAIN_LABELS_DIR" --features-source synthetic-smoke --out "$STUDENT_DIR" --steps "$STEPS" --device "$DEVICE"

run_cmd mkdir -p "$(dirname "$SCHEDULER_JSON")"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-scheduler \
  --trace "$TRACE_DIR" --policy online-proxy --budget "$BUDGET" --period "$PERIOD" --out "$SCHEDULER_JSON"

run_cmd mkdir -p "$(dirname "$EVAL_JSON")"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli eval-refresh \
  --trace "$TRACE_DIR" --labels-root "$OUT_ROOT" --scheduler "$SCHEDULER_JSON" --out "$EVAL_JSON"

run_cmd sh "$EXP_DIR/export_paper_json.sh" \
  --eval "$EVAL_JSON" --scheduler "$SCHEDULER_JSON" --ledger "$EXP_DIR/related_work_ledger.json" --out-dir "$EXPORT_DIR"
