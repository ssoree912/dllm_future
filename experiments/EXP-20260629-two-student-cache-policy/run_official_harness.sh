#!/bin/sh
set -eu

DRY_RUN=0
RETENTION_CHECKPOINT="${RETENTION_STUDENT_CHECKPOINT:-}"
REFRESH_CHECKPOINT="${REFRESH_VALUE_STUDENT_CHECKPOINT:-}"
FUTURE_UTILITY_SRC="${FUTURE_UTILITY_SRC:-/workspace/dllm/d_future/src}"
EVAL_SCRIPT="eval.py"
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_official_harness.sh [--dry-run] [options]

Options:
  --dry-run              Print command surface without executing.
  --retention-checkpoint PATH   Path to retention student checkpoint.
                                Default: $RETENTION_STUDENT_CHECKPOINT
  --refresh-checkpoint PATH     Path to refresh student checkpoint.
                                Default: $REFRESH_VALUE_STUDENT_CHECKPOINT
  --future-utility-src PATH     Path to d_future/src.
                                Default: $FUTURE_UTILITY_SRC or /workspace/dllm/d_future/src
  --eval-script PATH            Evaluation script. Default: eval.py
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --retention-checkpoint)
      RETENTION_CHECKPOINT="${2:?missing value for --retention-checkpoint}"
      shift 2
      ;;
    --refresh-checkpoint)
      REFRESH_CHECKPOINT="${2:?missing value for --refresh-checkpoint}"
      shift 2
      ;;
    --future-utility-src)
      FUTURE_UTILITY_SRC="${2:?missing value for --future-utility-src}"
      shift 2
      ;;
    --eval-script)
      EVAL_SCRIPT="${2:?missing value for --eval-script}"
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

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN=1"
  printf '+ cache=two_student_cache RETENTION_STUDENT_CHECKPOINT=%s REFRESH_VALUE_STUDENT_CHECKPOINT=%s FUTURE_UTILITY_SRC=%s %s %s\n' \
    "${RETENTION_CHECKPOINT:-<RETENTION_STUDENT_CHECKPOINT>}" \
    "${REFRESH_CHECKPOINT:-<REFRESH_VALUE_STUDENT_CHECKPOINT>}" \
    "$FUTURE_UTILITY_SRC" \
    "$PYTHON_BIN" \
    "$EVAL_SCRIPT"
  exit 0
fi

if [ -z "$RETENTION_CHECKPOINT" ]; then
  echo "missing: --retention-checkpoint (or set RETENTION_STUDENT_CHECKPOINT)" >&2
  exit 2
fi
if [ -z "$REFRESH_CHECKPOINT" ]; then
  echo "missing: --refresh-checkpoint (or set REFRESH_VALUE_STUDENT_CHECKPOINT)" >&2
  exit 2
fi

cache=two_student_cache \
  RETENTION_STUDENT_CHECKPOINT="$RETENTION_CHECKPOINT" \
  REFRESH_VALUE_STUDENT_CHECKPOINT="$REFRESH_CHECKPOINT" \
  FUTURE_UTILITY_SRC="$FUTURE_UTILITY_SRC" \
  "$PYTHON_BIN" "$EVAL_SCRIPT"
