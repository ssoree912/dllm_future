#!/bin/sh
set -eu

EVAL_JSON=""
SCHEDULER_JSON=""
OUT_DIR=""
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh export_paper_json.sh --eval EVAL_JSON --scheduler SCHEDULER_JSON --out-dir PATH

Writes:
  correlation_table.json
  scheduling_frontier.json
  cost_budget.json
  negative_refresh_slices.json
  retention_policy.json
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --eval)
      EVAL_JSON="${2:?missing value for --eval}"
      shift 2
      ;;
    --scheduler)
      SCHEDULER_JSON="${2:?missing value for --scheduler}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?missing value for --out-dir}"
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

if [ -z "$EVAL_JSON" ] || [ -z "$SCHEDULER_JSON" ] || [ -z "$OUT_DIR" ]; then
  usage >&2
  exit 2
fi

if [ -e "$OUT_DIR" ]; then
  echo "unsafe export: output directory already exists: $OUT_DIR" >&2
  exit 2
fi

if [ ! -f "$EVAL_JSON" ] || [ ! -f "$SCHEDULER_JSON" ]; then
  echo "missing input artifact" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

"$PYTHON_BIN" - "$EVAL_JSON" "$SCHEDULER_JSON" "$OUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

eval_path, scheduler_path, out_dir = map(Path, sys.argv[1:4])

eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
scheduler = json.loads(scheduler_path.read_text(encoding="utf-8"))

def section(name):
    value = eval_data.get(name, {})
    return value if isinstance(value, dict) else {}

def metric(src, *names):
    for name in names:
        if name in src:
            return src[name]
    return None

def present(value):
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in {"failed", "error", "not_available", "skipped"}:
        return False
    return True

def with_status(payload, available, reason):
    payload["status"] = "available" if available else "missing_input"
    if not available:
        payload["reason"] = reason
    return payload

def row_has_metric(row):
    label_keys = {"bucket", "component", "command", "decision", "name", "policy", "reason", "signal", "slice", "status", "url"}
    return any(present(value) for key, value in row.items() if key not in label_keys)

def slice_rows(slices):
    if isinstance(slices, list):
        return slices
    if not isinstance(slices, dict):
        return []
    rows = []
    for group, values in slices.items():
        if not isinstance(values, dict):
            continue
        for bucket, count in values.items():
            rows.append({"slice": group, "bucket": bucket, "count": count})
    return rows

e1, e2, e3, e5 = (section(n) for n in ("E1_correlation", "E2_scheduling", "E3_student", "E5_harmful_refresh"))

# Two-student specific: retention policy metrics
retention = scheduler.get("retention_policy", {}) if isinstance(scheduler.get("retention_policy"), dict) else {}
retention_rows = [
    {"step": step_data.get("step"), "retained": step_data.get("retained_count"), "dropped": step_data.get("dropped_count")}
    for step_data in (scheduler.get("steps") or [])
    if isinstance(step_data, dict) and step_data.get("retained_candidate_positions") is not None
]

correlation = {
    "stage": "B",
    "policy": "two-student",
    "table": "correlation",
    "source": str(eval_path),
    "columns": ["signal", "spearman", "kendall", "ndcg_at_budget", "recall_at_budget"],
    "rows": [
        {
            "signal": "two_student",
            "spearman": metric(e1, "spearman", "spearman_r"),
            "kendall": metric(e1, "kendall", "kendall_tau"),
            "ndcg_at_budget": metric(e1, "ndcg_at_budget", "ndcg@B"),
            "recall_at_budget": metric(e1, "recall_at_budget", "recall@B"),
        }
    ],
}
with_status(correlation, bool(correlation["rows"]) and any(present(v) for v in correlation["rows"][0].values()), "E1_correlation empty")

scheduling = {
    "stage": "B",
    "policy": "two-student",
    "plot": "scheduling_frontier",
    "source": str(eval_path),
    "scheduler_source": str(scheduler_path),
    "summary": {
        "policy": scheduler.get("policy", "two-student"),
        "regret_at_budget": metric(e2, "regret_at_budget", "regret@B"),
        "delta_nll": metric(e2, "delta_nll", "scheduler_delta_nll"),
        "throughput": metric(e2, "throughput", "tokens_per_second"),
    },
}
with_status(
    scheduling,
    any(present(v) for v in scheduling["summary"].values()),
    "E2_scheduling has missing or null metrics",
)

cost = {
    "stage": "B",
    "policy": "two-student",
    "table": "cost_budget",
    "rows": [
        {"component": "retention_student", "metrics": retention},
        {"component": "refresh_student", "metrics": e3.get("cost_budget", {})},
    ],
}
with_status(cost, any(row_has_metric(r["metrics"]) for r in cost["rows"] if isinstance(r["metrics"], dict)), "cost_budget metrics missing")

negative = {
    "stage": "B",
    "policy": "two-student",
    "plot": "negative_refresh_slices",
    "source": str(eval_path),
    "summary": {
        "frequency": metric(e5, "negative_frequency", "frequency"),
        "quality_delta_nll": metric(e5, "preserving_negative_refresh_quality_delta_nll"),
        "speed_impact": metric(e5, "preserving_negative_refresh_speed_impact"),
    },
    "slices": slice_rows(e5.get("negative_slices", e5.get("slices", {}))),
}
with_status(
    negative,
    any(present(v) for v in negative["summary"].values()) or bool(negative["slices"]),
    "E5_harmful_refresh has missing or null negative slice metrics",
)

retention_policy = {
    "stage": "B",
    "policy": "two-student",
    "table": "retention_policy",
    "source": str(scheduler_path),
    "retention_ratio": scheduler.get("retention_ratio"),
    "retention_keep_count": scheduler.get("retention_keep_count"),
    "aggregation_method": scheduler.get("aggregation_method", "layer_mean"),
    "refresh_subset_of_retained": True,
    "rows": retention_rows,
}
with_status(
    retention_policy,
    present(retention_policy.get("retention_ratio")) or present(retention_policy.get("retention_keep_count")),
    "retention policy config not found in scheduler output",
)

exports = {
    "correlation_table.json": correlation,
    "scheduling_frontier.json": scheduling,
    "cost_budget.json": cost,
    "negative_refresh_slices.json": negative,
    "retention_policy.json": retention_policy,
}

for name, payload in exports.items():
    (out_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

missing = sorted(n for n, p in exports.items() if p.get("status") != "available")
status = "exported" if not missing else "exported_with_unavailable"
print(json.dumps({"stage": "B", "policy": "two-student", "status": status, "out_dir": str(out_dir), "files": sorted(exports), "missing": missing}, sort_keys=True))
PY
