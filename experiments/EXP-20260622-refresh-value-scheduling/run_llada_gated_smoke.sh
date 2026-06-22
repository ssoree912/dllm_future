#!/bin/sh
set -eu

DRY_RUN=0
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
MODEL_CACHE="../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base"
MODEL_NAME="LLaDA-8B-Base"
DEVICE="cuda:0"
DTYPE="bfloat16"
MAX_NEW_TOKENS=128
BLOCK_LENGTH=32
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh run_llada_gated_smoke.sh [--dry-run] --out-root PATH [options]

Options:
  --dry-run              Print commands without executing them.
  --dataset PATH         JSONL dataset path. Default: ../data/gsm8k/test.jsonl
  --out-root PATH        Fresh output root for a real run.
  --model-cache PATH     Local LLaDA model cache path.
  --device DEVICE        Torch device. Default: cuda:0
  --dtype DTYPE          Torch dtype. Default: bfloat16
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

if [ "$DRY_RUN" -eq 1 ] && [ -z "$OUT_ROOT" ]; then
  OUT_ROOT="experiments/EXP-20260622-refresh-value-scheduling/runs/llada-DRY-RUN"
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

DOCTOR_JSON="$OUT_ROOT/doctor.json"
TRACE_DIR="$OUT_ROOT/trace"
GATE_JSON="$OUT_ROOT/stageb-llada-gate.json"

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

run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli doctor \
  --json \
  --model-cache "$MODEL_CACHE"

if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stageb_cli collect-trace --backend llada --model-path %s --model-name %s --device %s --dtype %s --dataset %s --limit 1 --max-new-tokens %s --block-length %s --policies dense periodic random --out %s\n' \
    "$PYTHON_BIN" "$MODEL_CACHE" "$MODEL_NAME" "$DEVICE" "$DTYPE" "$DATASET" "$MAX_NEW_TOKENS" "$BLOCK_LENGTH" "$TRACE_DIR"
  exit 0
fi

env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli doctor \
  --json \
  --model-cache "$MODEL_CACHE" > "$DOCTOR_JSON"

STATUS="$("$PYTHON_BIN" - "$DOCTOR_JSON" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(data.get("status", "unknown"))
PY
)"

if [ "$STATUS" != "ready" ]; then
  "$PYTHON_BIN" - "$DOCTOR_JSON" "$GATE_JSON" <<'PY'
import json
import sys
doctor = json.load(open(sys.argv[1], encoding="utf-8"))
payload = {
    "stage": "B",
    "status": "blocked_by_doctor",
    "doctor_status": doctor.get("status", "unknown"),
    "doctor": doctor,
}
json.dump(payload, open(sys.argv[2], "w", encoding="utf-8"), indent=2, sort_keys=True)
PY
  cat "$GATE_JSON"
  exit 0
fi

if ! env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli collect-trace --help | grep -q "llada"; then
  "$PYTHON_BIN" - "$GATE_JSON" <<'PY'
import json
import sys
payload = {
    "stage": "B",
    "status": "stageb_llada_backend_unavailable",
    "required_command": "future_utility.stageb_cli collect-trace --backend llada",
}
json.dump(payload, open(sys.argv[1], "w", encoding="utf-8"), indent=2, sort_keys=True)
PY
  cat "$GATE_JSON"
  exit 2
fi

env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli collect-trace \
  --backend llada \
  --model-path "$MODEL_CACHE" \
  --model-name "$MODEL_NAME" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --dataset "$DATASET" \
  --limit 1 \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$BLOCK_LENGTH" \
  --policies dense periodic random \
  --out "$TRACE_DIR"
