from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

from .records import JsonValue, RecordSchemaError
from .stagea_eval_metrics import (
    evaluate_bundle,
    fidelity_summary,
    gap_summary,
    gate_status,
    mean_available,
    moving_saliency,
    oracle_bundle,
    ranking_summary,
    signal_bundles,
    unavailable_diagnostics,
)
from .stagea_records import StageATeacherLabelArtifact, load_stagea_label_artifact
from .stagea_trace import load_stagea_trace_record

JsonNode: TypeAlias = JsonValue | list["JsonNode"] | dict[str, "JsonNode"]

SUPPORTED_RETENTIONS: Final = (0.75, 0.5, 0.25)
FORBIDDEN_STAGEA_KEYS: Final = frozenset(
    ("peak_allocated_gpu_memory", "TPS", "throughput", "latency", "physical_kv_bytes")
)
LEGACY_PROMPT_SUMMARY_KEYS: Final = frozenset(("avg_kept_prompt_tokens",))


@dataclass(frozen=True, slots=True)
class StageAEvalConfig:
    records: Path
    labels_root: Path
    retention: float


def evaluate_stagea_signals(config: StageAEvalConfig) -> dict[str, JsonNode]:
    _validate_retention(config.retention)
    _reject_legacy_summary_file(config.labels_root)
    traces = _load_trace_records(config.records)
    labels = _load_label_artifacts(config.labels_root)
    oracle = oracle_bundle(traces, labels)
    bundles = signal_bundles(traces, labels)
    metrics = {name: evaluate_bundle(bundle, oracle=oracle, retention=config.retention) for name, bundle in bundles.items()}
    payload: dict[str, JsonNode] = {
        "stage": "A",
        "bootstrap": False,
        "supported_retention_set": [float(value) for value in SUPPORTED_RETENTIONS],
        "retentions_evaluated": [float(config.retention)],
        "record_count": len(traces),
        "label_count": len(labels),
        "candidate_retention": mean_available(metrics, "candidate_retention"),
        "effective_total_retention": mean_available(metrics, "effective_total_retention"),
        "retention_metrics": {f"{config.retention:.2f}": metrics},
        "signals": metrics,
        "ranking_fidelity_summary": ranking_summary(metrics),
        "oracle_gap_summary": gap_summary(metrics),
        "fidelity_summary": fidelity_summary(bundles),
        "moving_saliency": moving_saliency(bundles, config.retention),
        "unavailable_diagnostics": unavailable_diagnostics(metrics),
        "gates": gate_status(metrics),
    }
    _assert_forbidden_keys_absent(payload)
    return payload


def write_stagea_eval(config: StageAEvalConfig, out: str | Path) -> dict[str, JsonNode]:
    payload = evaluate_stagea_signals(config)
    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def _load_trace_records(path: Path) -> tuple[StageATeacherLabelArtifact, ...]:
    records = tuple(load_stagea_trace_record(item) for item in _pt_paths(path))
    if not records:
        raise RecordSchemaError("records", "at least one Stage-A dense trace .pt", str(path))
    return records


def _load_label_artifacts(path: Path) -> tuple[StageATeacherLabelArtifact, ...]:
    if path.is_file() and path.suffix != ".pt":
        return ()
    labels: list[StageATeacherLabelArtifact] = []
    for item in _pt_paths(path):
        artifact = load_stagea_label_artifact(item)
        if artifact.teacher_name != "dense_trace":
            labels.append(artifact)
    return tuple(labels)


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,) if path.suffix == ".pt" else ()
    if not path.exists():
        raise RecordSchemaError("path", "existing file or directory", str(path))
    return tuple(sorted(path.rglob("*.pt")))


def _validate_retention(retention: float) -> None:
    if retention <= 0.0 or retention > 1.0:
        raise RecordSchemaError("retention", "(0, 1]", str(retention))


def _reject_legacy_summary_file(path: Path) -> None:
    if not path.is_file() or path.suffix != ".json":
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and LEGACY_PROMPT_SUMMARY_KEYS.intersection(payload.keys()):
        raise RecordSchemaError("labels_root", "Stage-A v2 labels", "legacy prompt ablation summary")


def _assert_forbidden_keys_absent(payload: dict[str, JsonNode]) -> None:
    leaked = _forbidden_keys_in_node(payload)
    if leaked:
        raise RecordSchemaError("stagea eval json", "no memory/TPS/latency keys", ",".join(sorted(leaked)))


def _forbidden_keys_in_node(value: JsonNode) -> frozenset[str]:
    if isinstance(value, dict):
        leaked = set(FORBIDDEN_STAGEA_KEYS.intersection(value.keys()))
        for child in value.values():
            leaked.update(_forbidden_keys_in_node(child))
        return frozenset(leaked)
    if isinstance(value, list):
        leaked: set[str] = set()
        for child in value:
            leaked.update(_forbidden_keys_in_node(child))
        return frozenset(leaked)
    return frozenset()
