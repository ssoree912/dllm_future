#!/bin/sh
set -eu

DRY_RUN=0
TRACE_DIR=""
OUT_ROOT=""
BUDGET=4
PERIOD=8
FAST_DLLM_REPO="${FAST_DLLM_REPO:-/nonexistent/fast-dllm}"
DKV_CACHE_REPO="${DKV_CACHE_REPO:-/nonexistent/dkv-cache}"
DLLM_CACHE_REPO="${DLLM_CACHE_REPO:-/nonexistent/dllm-cache}"
DYLLM_REPO="${DYLLM_REPO:-/nonexistent/dyllm}"
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_baselines.sh [--dry-run] --trace TRACE_DIR --out-root PATH

Options:
  --dry-run              Print commands without executing them.
  --trace PATH           Stage-B trace directory from collect-trace.
  --out-root PATH        Fresh output root for a real run.
  --budget N             Scheduler refresh budget. Default: 4
  --period N             Full-refresh period. Default: 8
  --fast-dllm-repo PATH  External Fast-dLLM repo path.
  --dkv-cache-repo PATH  External dKV-Cache repo path.
  --dllm-cache-repo PATH External dLLM-Cache repo path.
  --dyllm-repo PATH      External DyLLM repo path.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --trace)
      TRACE_DIR="${2:?missing value for --trace}"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="${2:?missing value for --out-root}"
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
    --fast-dllm-repo)
      FAST_DLLM_REPO="${2:?missing value for --fast-dllm-repo}"
      shift 2
      ;;
    --dkv-cache-repo)
      DKV_CACHE_REPO="${2:?missing value for --dkv-cache-repo}"
      shift 2
      ;;
    --dllm-cache-repo)
      DLLM_CACHE_REPO="${2:?missing value for --dllm-cache-repo}"
      shift 2
      ;;
    --dyllm-repo)
      DYLLM_REPO="${2:?missing value for --dyllm-repo}"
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
  OUT_ROOT="experiments/EXP-20260622-refresh-value-scheduling/runs/baselines-DRY-RUN"
fi

if [ -z "$TRACE_DIR" ]; then
  echo "missing required --trace" >&2
  exit 2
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
  if [ ! -d "$TRACE_DIR" ]; then
    echo "missing trace directory: $TRACE_DIR" >&2
    exit 2
  fi
  mkdir -p "$OUT_ROOT"
fi

run_cmd() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '+ %s\n' "$*"
  else
    "$@"
  fi
}

run_external_baseline() {
  baseline="$1"
  repo="$2"
  out="$3"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stageb_cli run-baseline --baseline %s --repo %s --out %s\n' \
      "$PYTHON_BIN" "$baseline" "$repo" "$out"
    return 0
  fi
  status=0
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-baseline \
    --baseline "$baseline" --repo "$repo" --out "$out" || status="$?"
  if [ "$status" -eq 0 ]; then
    return 0
  fi
  if [ -s "$out" ]; then
    echo "baseline $baseline returned status $status; artifact recorded at $out"
    return 0
  fi
  return "$status"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN=1"
fi

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-scheduler \
  --trace "$TRACE_DIR" --policy dense --budget "$BUDGET" --period "$PERIOD" --out "$OUT_ROOT/dense.json"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-scheduler \
  --trace "$TRACE_DIR" --policy dllm-cache-local --budget "$BUDGET" --period "$PERIOD" --out "$OUT_ROOT/dllm-cache-local.json"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-scheduler \
  --trace "$TRACE_DIR" --policy d2cache-local --budget "$BUDGET" --period "$PERIOD" --out "$OUT_ROOT/d2cache-local.json"

run_external_baseline fast-dllm "$FAST_DLLM_REPO" "$OUT_ROOT/fast-dllm.json"
run_external_baseline dkv-cache "$DKV_CACHE_REPO" "$OUT_ROOT/dkv-cache.json"
run_external_baseline dllm-cache "$DLLM_CACHE_REPO" "$OUT_ROOT/dllm-cache.json"
run_external_baseline dyllm "$DYLLM_REPO" "$OUT_ROOT/dyllm.json"
