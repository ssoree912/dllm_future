#!/bin/sh
set -eu

EVAL_JSON=""
SCHEDULER_JSON=""
LEDGER_JSON=""
OUT_DIR=""
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"

usage() {
  cat <<'EOF'
Usage: sh export_paper_json.sh --eval EVAL_JSON --scheduler SCHEDULER_JSON --ledger LEDGER_JSON --out-dir PATH

Writes:
  correlation_table.json
  scheduling_frontier.json
  cost_budget.json
  negative_refresh_slices.json
  baseline_status.json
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
    --ledger)
      LEDGER_JSON="${2:?missing value for --ledger}"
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

if [ -z "$EVAL_JSON" ] || [ -z "$SCHEDULER_JSON" ] || [ -z "$LEDGER_JSON" ] || [ -z "$OUT_DIR" ]; then
  usage >&2
  exit 2
fi

if [ -e "$OUT_DIR" ]; then
  echo "unsafe export: output directory already exists: $OUT_DIR" >&2
  exit 2
fi

if [ ! -f "$EVAL_JSON" ] || [ ! -f "$SCHEDULER_JSON" ] || [ ! -f "$LEDGER_JSON" ]; then
  echo "missing input artifact" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

"$PYTHON_BIN" - "$EVAL_JSON" "$SCHEDULER_JSON" "$LEDGER_JSON" "$OUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

eval_path, scheduler_path, ledger_path, out_dir = map(Path, sys.argv[1:5])

eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
scheduler = json.loads(scheduler_path.read_text(encoding="utf-8"))
ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

def section(name):
    value = eval_data.get(name, {})
    return value if isinstance(value, dict) else {}

def metric(src, *names):
    for name in names:
        if name in src:
            return src[name]
    return None

def first_present(*values):
    return next((value for value in values if present(value)), None)

def unavailable_status(value):
    if not isinstance(value, str): return False
    normalized = value.strip().lower()
    explicit = {"failed", "error", "not_available", "not_applicable", "skipped"}
    return normalized != "available" and ("unavailable" in normalized or normalized.startswith("missing") or normalized in explicit)

def present(value):
    if value is None or unavailable_status(value): return False
    if not isinstance(value, dict):
        return True
    if unavailable_status(value.get("status")):
        return False
    metadata_keys = {"status", "reason", "message", "detail"}
    return any(present(item) for key, item in value.items() if key not in metadata_keys)

def metrics_present(payload, names):
    return all(present(payload.get(name)) for name in names)

def row_has_metric(row):
    label_keys = {"bucket", "component", "command", "decision", "name", "policy", "reason", "signal", "slice", "status", "url"}
    return any(present(value) for key, value in row.items() if key not in label_keys)

def nonempty_dict(value):
    return value if isinstance(value, dict) and any(present(item) for item in value.values()) else {}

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

def with_status(payload, available, reason):
    payload["status"] = "available" if available else "missing_input"
    if not available:
        payload["reason"] = reason
    return payload

e1, e2, e3, e4, e5 = (section(name) for name in ("E1_correlation", "E2_scheduling", "E3_student", "E4_ablation", "E5_harmful_refresh"))

correlation_rows = [
    {
        "signal": "signed_teacher",
        "spearman": metric(e1, "spearman", "Spearman", "spearman_r"),
        "kendall": metric(e1, "kendall", "Kendall", "kendall_tau"),
        "ndcg_at_budget": metric(e1, "ndcg_at_budget", "NDCG@B", "ndcg@B", "ndcg_at_b"),
        "recall_at_budget": metric(e1, "recall_at_budget", "recall@B", "recall_at_b"),
    }
]
if not any(row_has_metric(row) for row in correlation_rows):
    correlation_rows = [
        {"signal": signal, "spearman": metric(values, "spearman", "spearman_r"), "kendall": metric(values, "kendall", "kendall_tau"), "ndcg_at_budget": metric(values, "ndcg_at_budget", "ndcg@B", "ndcg_at_b"), "recall_at_budget": metric(values, "recall_at_budget", "recall@B", "recall_at_b")}
        for signal, values in e1.items()
        if isinstance(values, dict)
    ]

correlation = {
    "stage": "B",
    "table": "correlation",
    "source": str(eval_path),
    "columns": ["signal", "spearman", "kendall", "ndcg_at_budget", "recall_at_budget"],
    "rows": correlation_rows,
}
with_status(
    correlation,
    bool(correlation["rows"])
    and all(metrics_present(row, ("spearman", "kendall", "ndcg_at_budget", "recall_at_budget")) for row in correlation["rows"]),
    "E1_correlation has missing or null metric rows",
)

frontier_rows = e2.get("frontier", [])
if not isinstance(frontier_rows, list):
    frontier_rows = []
if not frontier_rows:
    frontier_rows = [
        {"policy": e2.get("policy", scheduler.get("policy")), "delta_nll": metric(e2, "delta_nll", "scheduler_delta_nll"), "throughput": metric(e2, "throughput", "tokens_per_second", "scheduler_throughput"), "accuracy": metric(e2, "scheduler_accuracy"), "candidate_refresh_total": metric(e2.get("policy_metrics", {}) if isinstance(e2.get("policy_metrics"), dict) else {}, "candidate_refresh_total")}
    ]

cost_fields = nonempty_dict(scheduler.get("cost_metadata")) or nonempty_dict(e2.get("cost_budget_fields")) or nonempty_dict(e1.get("cost_budget_fields"))
student_cost = nonempty_dict(e3.get("cost_budget")) or {"decision_cost_fraction_of_saved_refresh_compute": e3.get("decision_cost_fraction_of_saved_refresh_compute"), "train_loss": e3.get("train_loss")}

scheduling = {
    "stage": "B",
    "plot": "scheduling_frontier",
    "source": str(eval_path),
    "scheduler_source": str(scheduler_path),
    "rows": frontier_rows,
    "summary": {
        "policy": scheduler.get("policy", e2.get("policy")),
        "max_refresh_per_step": scheduler.get("max_refresh_per_step"),
        "regret_at_budget": first_present(
            metric(e2, "regret_at_budget", "regret@B", "regret_at_b"),
            metric(e1, "regret@B"),
        ),
        "delta_nll": metric(e2, "delta_nll", "scheduler_delta_nll"),
        "throughput": metric(e2, "throughput", "tokens_per_second", "scheduler_throughput"),
    },
}
with_status(
    scheduling,
    metrics_present(scheduling["summary"], ("regret_at_budget", "delta_nll", "throughput"))
    or any(isinstance(row, dict) and metrics_present(row, ("delta_nll", "throughput")) for row in scheduling["rows"]),
    "E2_scheduling has missing or null frontier/summary metrics",
)

cost = {
    "stage": "B",
    "table": "cost_budget",
    "source": str(eval_path),
    "rows": [
        {"component": "scheduler", "metrics": cost_fields},
        {"component": "policy", "metrics": nonempty_dict(scheduler.get("policy_metrics")) or nonempty_dict(e2.get("policy_metrics"))},
        {"component": "student", "metrics": student_cost},
        {"component": "ablation", "metrics": nonempty_dict(e4.get("cost_budget"))},
    ],
}
with_status(
    cost,
    any(isinstance(row["metrics"], dict) and row_has_metric(row["metrics"]) for row in cost["rows"]),
    "cost_budget metrics are missing or null",
)

negative = {
    "stage": "B",
    "plot": "negative_refresh_slices",
    "source": str(eval_path),
    "summary": {
        "frequency": metric(e5, "negative_frequency", "negative_refresh_frequency", "frequency"),
        "quality_delta_nll": metric(e5, "preserving_negative_refresh_quality_delta_nll"),
        "speed_impact": metric(e5, "preserving_negative_refresh_speed_impact"),
        "preserved_signed_values": metric(e5, "preserved_signed_values", "signed_values_preserved"),
        "negative_refresh_count": metric(e5, "negative_refresh_count"),
    },
    "distribution": e5.get("negative_refresh_distribution", {}),
    "slices": slice_rows(e5.get("negative_slices", e5.get("slices", {"age": e5.get("slices_by_age"), "denoising_phase": e5.get("slices_by_denoising_phase"), "layer": e5.get("slices_by_layer"), "token_type": e5.get("slices_by_token_type")}))),
}
with_status(
    negative,
    metrics_present(negative["summary"], ("frequency", "quality_delta_nll", "speed_impact"))
    or any(isinstance(row, dict) and row_has_metric(row) for row in negative["slices"]),
    "E5_harmful_refresh has missing or null negative slice metrics",
)

baseline = {
    "stage": "B",
    "table": "baseline_status",
    "source": str(ledger_path),
    "checked_at": ledger.get("checked_at"),
    "rows": [
        {
            "name": item.get("name"),
            "url": item.get("url"),
            "status": item.get("status"),
            "decision": item.get("decision"),
            "command": item.get("command"),
        }
        for item in ledger.get("entries", [])
    ],
}
with_status(
    baseline,
    bool(baseline["rows"]) and all(present(row.get("status")) for row in baseline["rows"]),
    "baseline ledger has no entries or null statuses",
)

exports = {
    "correlation_table.json": correlation,
    "scheduling_frontier.json": scheduling,
    "cost_budget.json": cost,
    "negative_refresh_slices.json": negative,
    "baseline_status.json": baseline,
}

for name, payload in exports.items():
    (out_dir / name).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

missing = sorted(name for name, payload in exports.items() if payload.get("status") != "available")
status = "exported" if not missing else "exported_with_unavailable"
print(json.dumps({"stage": "B", "status": status, "out_dir": str(out_dir), "files": sorted(exports), "missing": missing}, sort_keys=True))
PY
