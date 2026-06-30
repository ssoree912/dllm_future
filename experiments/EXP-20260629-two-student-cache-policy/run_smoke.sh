#!/bin/sh
set -eu

DRY_RUN=0
SYNTHETIC=0
DATASET="../data/gsm8k/test.jsonl"
OUT_ROOT=""
LIMIT=1
MAX_NEW_TOKENS=16
BLOCK_LENGTH=8
BUDGET=4
RETENTION_RATIO=0.75
PERIOD=8
EPOCHS=2
DEVICE="${DLLM_DEVICE:-cuda:1}"
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"
EXP_DIR="experiments/EXP-20260629-two-student-cache-policy"

usage() {
  cat <<'EOF'
Usage: sh run_smoke.sh [--dry-run] [--synthetic] --out-root PATH [options]

Options:
  --dry-run              Print commands without executing them.
  --synthetic            Self-contained run using a synthetic backend (no real dataset required).
  --dataset PATH         JSONL dataset path. Default: ../data/gsm8k/test.jsonl
  --out-root PATH        Fresh output root for a real run.
  --limit N              Prompt count. Default: 1
  --max-new-tokens N     Generated token budget. Default: 16
  --block-length N       Block length. Default: 8
  --budget N             Scheduler refresh budget. Default: 4
  --retention-ratio R    Fraction of candidates to keep (0,1]. Default: 0.75
  --period N             Full-refresh period. Default: 8
  --epochs N             Student train epochs. Default: 2
  --device DEVICE        Training device. Default: ${DLLM_DEVICE:-cuda:1}
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --synthetic)
      SYNTHETIC=1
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
    --budget)
      BUDGET="${2:?missing value for --budget}"
      shift 2
      ;;
    --retention-ratio)
      RETENTION_RATIO="${2:?missing value for --retention-ratio}"
      shift 2
      ;;
    --period)
      PERIOD="${2:?missing value for --period}"
      shift 2
      ;;
    --epochs)
      EPOCHS="${2:?missing value for --epochs}"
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

if [ "$DRY_RUN" -eq 1 ] && [ -z "$OUT_ROOT" ]; then
  OUT_ROOT="$EXP_DIR/runs/DRY-RUN"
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
  if [ "$SYNTHETIC" -eq 0 ] && [ ! -f "$DATASET" ]; then
    echo "missing dataset: $DATASET (use --synthetic for a self-contained run)" >&2
    exit 2
  fi
  mkdir -p "$OUT_ROOT"
fi

TRACE_DIR="$OUT_ROOT/trace"
RETENTION_LABELS_DIR="$OUT_ROOT/retention-labels"
RETENTION_FEATURES_DIR="$OUT_ROOT/retention-features"
RETENTION_STUDENT_DIR="$OUT_ROOT/retention-student"
FINITE_DIR="$OUT_ROOT/refresh-labels-finite"
GRADIENT_DIR="$OUT_ROOT/refresh-labels-gradient"
PROXY_DIR="$OUT_ROOT/refresh-labels-proxy"
TRAIN_LABELS_DIR="$OUT_ROOT/refresh-train-labels"
REFRESH_STUDENT_DIR="$OUT_ROOT/refresh-student"
SCHEDULER_JSON="$OUT_ROOT/scheduler/two-student.json"
EVAL_JSON="$OUT_ROOT/eval/e1-e5.json"
EXPORT_DIR="$OUT_ROOT/paper_exports"
CURRENT_ATTENTION_PT="$OUT_ROOT/current-attention/current-attention.pt"
FUTURE_ATTENTION_PT="$OUT_ROOT/future-attention/future-attention.pt"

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

SYNTHETIC_JSONL=""
if [ "$SYNTHETIC" -eq 1 ]; then
  SYNTHETIC_JSONL="$(mktemp /tmp/two_student_synthetic_XXXXXX.jsonl)"
  printf '{"question":"What is 2+2?","answer":"4"}\n' > "$SYNTHETIC_JSONL"
  DATASET="$SYNTHETIC_JSONL"
fi

cleanup() {
  if [ -n "$SYNTHETIC_JSONL" ] && [ -f "$SYNTHETIC_JSONL" ]; then
    rm -f "$SYNTHETIC_JSONL"
  fi
}
trap cleanup EXIT

# Step 1: Collect Stage-B trace
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli collect-trace \
  --backend synthetic \
  --dataset "$DATASET" \
  --limit "$LIMIT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --block-length "$BLOCK_LENGTH" \
  --policies dense \
  --out "$TRACE_DIR"

# Step 2: Create a synthetic retention label artifact (no real attention rollout required).
#         The build-retention-labels command requires attention rollout files that are
#         only available after running the full Stage-A trace pipeline. For synthetic
#         smoke we create a minimal label file directly.
SYNTHETIC_LABEL_PT="$RETENTION_LABELS_DIR/synthetic-label.pt"
if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stagea_cli build-retention-labels --current-attention %s --future-attention %s --out %s\n' \
    "$PYTHON_BIN" "$CURRENT_ATTENTION_PT" "$FUTURE_ATTENTION_PT" "$RETENTION_LABELS_DIR"
  printf '+ mkdir -p %s\n' "$RETENTION_LABELS_DIR"
  printf '+ %s -c "import sys; sys.path.insert(0,\"src\"); <create_synthetic_retention_label> --out %s"\n' \
    "$PYTHON_BIN" "$SYNTHETIC_LABEL_PT"
else
  mkdir -p "$RETENTION_LABELS_DIR"
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" - "$SYNTHETIC_LABEL_PT" <<'SYNTH_LABEL_PY'
import sys
import torch
from pathlib import Path
from future_utility.stagea_record_contracts import (
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
)
from future_utility.stagea_records import save_stagea_label_artifact, StageATeacherLabelArtifact

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)

n_cands = 4
n_layers = 2
prompt_len = 2
response_len = 6

artifact = StageATeacherLabelArtifact(
    sample_id="synthetic-000",
    dataset_name="synthetic",
    split="test",
    model_name="synthetic",
    decoding_config_hash="0000",
    input_ids=torch.arange(prompt_len + response_len, dtype=torch.long),
    prompt_len=prompt_len,
    block_index=0,
    decision_step=3,
    candidate_scope="response_nonactive",
    candidate_positions=tuple(
        StageACandidatePosition(position=prompt_len + i, region="decoded_prefix")
        for i in range(n_cands)
    ),
    protected_prompt_positions=torch.arange(prompt_len, dtype=torch.long),
    protected_active_positions=torch.tensor([prompt_len + n_cands, prompt_len + n_cands + 1], dtype=torch.long),
    decision_protocol=StageADecisionProtocol(),
    horizon_events=(StageAHorizonEvent(position=prompt_len + n_cands, token_id=1, event_step=1),),
    layer_indices=tuple(range(n_layers)),
    teacher_name="stagea_retention_labels_v1",
    utility_raw=torch.randn(n_layers, n_cands),
    utility_normalized=torch.zeros(n_layers, n_cands),
    observed_mask=torch.ones(n_layers, n_cands, dtype=torch.bool),
    valid_layer_flags=torch.ones(n_layers, dtype=torch.bool),
    raw_scale_summary={},
    cost_metadata={},
    coverage_metadata={},
)
save_stagea_label_artifact(artifact, out)
print(f"synthetic retention label written to {out}")
SYNTH_LABEL_PY
fi

# Step 3: Build Stage-A retention features from synthetic label
if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stagea_cli build-retention-features --labels %s --source synthetic-smoke --out %s\n' \
    "$PYTHON_BIN" "$SYNTHETIC_LABEL_PT" "$RETENTION_FEATURES_DIR"
else
  run_cmd mkdir -p "$RETENTION_FEATURES_DIR"
fi
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli build-retention-features \
  --labels "$SYNTHETIC_LABEL_PT" \
  --source synthetic-smoke \
  --out "$RETENTION_FEATURES_DIR"

# Step 4: Train Stage-A retention student
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli train-retention-student \
  --labels "$RETENTION_FEATURES_DIR" \
  --out "$RETENTION_STUDENT_DIR" \
  --epochs "$EPOCHS" \
  --device "$DEVICE"

# Step 5: Label Stage-B refresh with finite oracle
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli label-finite \
  --trace "$TRACE_DIR" \
  --out "$FINITE_DIR"

# Step 6 (optional): Label Stage-B refresh with gradient and proxy
if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src %s -m future_utility.stageb_cli label-gradient --trace %s --out %s\n' \
    "$PYTHON_BIN" "$TRACE_DIR" "$GRADIENT_DIR"
fi
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli label-proxy \
  --trace "$TRACE_DIR" \
  --out "$PROXY_DIR"

# Step 7: Merge labels for refresh student training
run_cmd mkdir -p "$TRAIN_LABELS_DIR"
if [ "$DRY_RUN" -eq 1 ]; then
  printf '+ find %s -maxdepth 1 -type f -name '\''*.pt'\'' -exec cp {} %s/ ;\n' "$FINITE_DIR" "$TRAIN_LABELS_DIR"
else
  find "$FINITE_DIR" -maxdepth 1 -type f -name '*.pt' -exec sh -c 'dst="$1"; shift; cp "$@" "$dst"/' sh "$TRAIN_LABELS_DIR" {} +
fi

# Step 8: Train Stage-B refresh student
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli train-student \
  --labels "$TRAIN_LABELS_DIR" \
  --features-source synthetic-smoke \
  --out "$REFRESH_STUDENT_DIR" \
  --epochs "$EPOCHS" \
  --device "$DEVICE"

# Step 9: Run two-student scheduler
run_cmd mkdir -p "$(dirname "$SCHEDULER_JSON")"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli run-scheduler \
  --trace "$TRACE_DIR" \
  --policy two-student \
  --budget "$BUDGET" \
  --period "$PERIOD" \
  --student-checkpoint "$REFRESH_STUDENT_DIR" \
  --retention-checkpoint "$RETENTION_STUDENT_DIR" \
  --retention-ratio "$RETENTION_RATIO" \
  --out "$SCHEDULER_JSON"

# Step 10: Evaluate refresh quality
run_cmd mkdir -p "$(dirname "$EVAL_JSON")"
run_cmd env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stageb_cli eval-refresh \
  --trace "$TRACE_DIR" \
  --labels-root "$OUT_ROOT" \
  --scheduler "$SCHEDULER_JSON" \
  --out "$EVAL_JSON"

# Step 11: Export paper JSON
run_cmd sh "$EXP_DIR/export_paper_json.sh" \
  --eval "$EVAL_JSON" \
  --scheduler "$SCHEDULER_JSON" \
  --out-dir "$EXPORT_DIR"
