from __future__ import annotations

import json
from pathlib import Path

import torch

from .records import RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_eval_harmful import e5_harmful_refresh, observed_values
from .stageb_refresh_eval_metrics import e1_correlation, e2_scheduling, e3_student, e4_ablation
from .stageb_refresh_eval_types import EvalJsonValue, StageBRefreshEvalInputs
from .stageb_refresh_records import load_stageb_refresh_artifact

REQUIRED_EVAL_SECTIONS = (
    "E1_correlation",
    "E2_scheduling",
    "E3_student",
    "E4_ablation",
    "E5_harmful_refresh",
)


def evaluate_stageb_refresh(
    trace: str | Path,
    labels_root: str | Path,
    scheduler: str | Path,
) -> dict[str, EvalJsonValue]:
    inputs = _load_eval_inputs(Path(trace), Path(labels_root), Path(scheduler))
    teacher = observed_values(inputs.finite_labels)
    _expect_signed_finite_teacher(inputs.finite_labels, teacher)
    proxy = _proxy_values(inputs.proxy_labels, teacher)
    report: dict[str, EvalJsonValue] = {
        "stage": "B",
        "decision_count": len(inputs.trace_records),
        "E1_correlation": e1_correlation(teacher, proxy, inputs),
        "E2_scheduling": e2_scheduling(teacher, inputs),
        "E3_student": e3_student(inputs),
        "E4_ablation": e4_ablation(teacher, proxy, inputs),
        "E5_harmful_refresh": e5_harmful_refresh(inputs.finite_labels, inputs),
    }
    validate_stageb_refresh_eval_report(report)
    return report


def write_stageb_refresh_eval_report(
    trace: str | Path,
    labels_root: str | Path,
    scheduler: str | Path,
    out: str | Path,
) -> dict[str, EvalJsonValue]:
    report = evaluate_stageb_refresh(trace, labels_root, scheduler)
    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def validate_stageb_refresh_eval_report(report: dict[str, EvalJsonValue]) -> None:
    if report.get("stage") != "B":
        raise RecordSchemaError("stage", "B", str(report.get("stage", "missing")))
    for section in REQUIRED_EVAL_SECTIONS:
        if section not in report:
            raise RecordSchemaError("eval report section", section, "missing")
    e5 = report["E5_harmful_refresh"]
    if not isinstance(e5, dict):
        raise RecordSchemaError("E5_harmful_refresh", "object", type(e5).__name__)
    if e5.get("signed_values_collapsed_to_abs_risk") is not False:
        raise RecordSchemaError("signed values", "not collapsed to absolute risk", "collapsed")
    if int(e5.get("negative_refresh_count", 0)) <= 0:
        raise RecordSchemaError("E5_harmful_refresh", "negative T<0 observations", "none")


def _load_eval_inputs(
    trace: Path,
    labels_root: Path,
    scheduler: Path,
) -> StageBRefreshEvalInputs:
    return StageBRefreshEvalInputs(
        trace_records=_load_records(trace),
        finite_labels=_load_label_family(labels_root, "task-4-labels", "finite_delta_nll"),
        gradient_labels=_load_label_family(labels_root, "task-5-labels", "signed_gradient_cache_delta"),
        proxy_labels=_load_label_family(labels_root, "task-6-labels", "online_refresh_proxy"),
        scheduler_payload=_load_scheduler_payload(scheduler),
        student_metrics=_load_student_metrics(labels_root),
    )


def _load_records(path: Path) -> tuple[StageBRefreshDecisionArtifact, ...]:
    paths = tuple(sorted(path.rglob("*.pt"))) if path.is_dir() else (path,)
    if not paths:
        raise RecordSchemaError("trace", "at least one Stage-B .pt artifact", str(path))
    return tuple(load_stageb_refresh_artifact(item) for item in paths)


def _load_label_family(
    labels_root: Path,
    directory_name: str,
    source_marker: str,
) -> tuple[StageBRefreshDecisionArtifact, ...]:
    directory = labels_root / directory_name
    direct_paths = tuple(sorted(directory.glob("*.pt"))) if directory.exists() else ()
    labels = _load_matching_labels(direct_paths, source_marker)
    if labels:
        return labels
    paths = tuple(sorted(labels_root.rglob("*.pt"))) if labels_root.exists() else ()
    return _load_matching_labels(paths, source_marker)


def _load_matching_labels(
    paths: tuple[Path, ...],
    source_marker: str,
) -> tuple[StageBRefreshDecisionArtifact, ...]:
    labels = []
    for path in paths:
        try:
            labels.append(load_stageb_refresh_artifact(path))
        except Exception:
            pass
    return tuple(label for label in labels if source_marker in label.refresh_value_source)


def _load_scheduler_payload(path: Path) -> dict[str, EvalJsonValue]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RecordSchemaError("scheduler", "JSON object", type(payload).__name__)
    if payload.get("stage") != "B":
        raise RecordSchemaError("scheduler.stage", "B", str(payload.get("stage", "missing")))
    return payload


def _load_student_metrics(labels_root: Path) -> dict[str, EvalJsonValue]:
    for directory_name in ("task-7-v2-student", "task-7-student"):
        path = labels_root / directory_name / "train_metrics.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
    return {"status": "student_metrics_unavailable"}


def _proxy_values(
    labels: tuple[StageBRefreshDecisionArtifact, ...],
    teacher: torch.Tensor,
) -> torch.Tensor:
    values = tuple(label.utility_raw[label.observed_mask].to(dtype=torch.float32) for label in labels)
    if not values:
        return torch.zeros_like(teacher)
    proxy = torch.cat(values)
    if proxy.numel() == teacher.numel():
        return proxy
    count = min(int(proxy.numel()), int(teacher.numel()))
    padded = torch.zeros_like(teacher)
    padded[:count] = proxy[:count]
    return padded


def _expect_signed_finite_teacher(
    labels: tuple[StageBRefreshDecisionArtifact, ...],
    observed: torch.Tensor,
) -> None:
    signed = all(bool(label.raw_metadata.get("signed", False)) for label in labels)
    if not signed or not bool(torch.any(observed < 0.0)):
        raise RecordSchemaError(
            "signed finite teacher",
            "signed labels with observed T < 0",
            "unsigned_or_positive_only",
        )
