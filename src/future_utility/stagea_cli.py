from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .llada_env import LLaDADoctorConfig, inspect_llada_environment
from .records import JsonValue, RecordSchemaError
from .stagea_attention import attach_synthetic_attention, label_attention_records
from .stagea_cli_parser import build_stagea_parser
from .stagea_eval import StageAEvalConfig, write_stagea_eval
from .stagea_llada_trace import collect_llada_dense_trace
from .stagea_loo import write_gradient_labels, write_loo_labels
from .stagea_records import StageATeacherLabelArtifact, load_stagea_label_artifact
from .stagea_retention_features import FEATURE_CONTRACT as RETENTION_FEATURE_CONTRACT
from .stagea_retention_features import STAGEA_RETENTION_FEATURE_SCHEMA, StageARetentionFeatures, build_retention_features_from_stagea_record, build_retention_features_from_stageb_record, load_stagea_retention_feature_batches, save_retention_feature_batch_direct, save_stagea_retention_feature_artifact
from .stagea_retention_labels import STAGEA_RETENTION_LABEL_SCHEMA, dry_run_stagea_retention_label_writer, write_stagea_retention_label_artifact
from .stagea_retention_student import CHECKPOINT_SCHEMA as STAGEA_RETENTION_STUDENT_SCHEMA
from .stagea_retention_student import evaluate_stagea_retention_student, train_stagea_retention_student
from .stagea_student import DEFAULT_HIDDEN_DIM, DEFAULT_PRIOR_DIM, evaluate_stagea_student, train_stagea_student
from .stagea_student_features import write_synthetic_smoke_feature_artifacts
from .stagea_trace import SyntheticTraceConfig, collect_synthetic_dense_trace, inspect_trace

CliJsonValue = JsonValue | list[int] | list[str]


def main() -> int:
    parser = build_stagea_parser()
    args = parser.parse_args()
    try:
        match args.command:
            case "doctor":
                print(json.dumps(inspect_llada_environment(LLaDADoctorConfig(model_cache=Path(args.model_cache))).to_jsonable(), sort_keys=True))
                return 0
            case "collect-trace":
                return _collect_trace(parser, args)
            case "inspect-trace":
                print(json.dumps(inspect_trace(tuple(Path(path) for path in args.paths)).to_jsonable(), sort_keys=True))
                return 0
            case "label":
                print(json.dumps(_label_records(args), sort_keys=True))
                return 0
            case "build-student-features":
                print(json.dumps(_build_student_features(args), sort_keys=True))
                return 0
            case "build-retention-labels":
                print(json.dumps(_build_retention_labels(args), sort_keys=True))
                return 0
            case "build-retention-features":
                print(json.dumps(_build_retention_features(args), sort_keys=True))
                return 0
            case "eval-signals":
                payload = write_stagea_eval(StageAEvalConfig(records=Path(args.records), labels_root=Path(args.labels_root), retention=float(args.retention)), Path(args.out))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case "train-student":
                payload = train_stagea_student(Path(args.labels), Path(args.out), steps=int(args.steps), device=str(args.device), seed=int(args.seed))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case "eval-student":
                payload = evaluate_stagea_student(Path(args.checkpoint), Path(args.labels), retention=float(args.retention))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case "train-retention-student":
                print(json.dumps(_train_retention_student(args), sort_keys=True))
                return 0
            case "eval-retention-student":
                print(json.dumps(_eval_retention_student(args), sort_keys=True))
                return 0
            case unreachable:
                parser.error(f"unsupported command: {unreachable}")
    except RecordSchemaError as exc:
        parser.error(str(exc))
        return 2

def _collect_trace(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    match args.backend:
        case "synthetic":
            paths = collect_synthetic_dense_trace(SyntheticTraceConfig(dataset_path=Path(args.dataset), out_dir=Path(args.out), limit=int(args.limit), max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), seed=int(args.seed), num_layers=int(args.num_layers)))
            attach_synthetic_attention(paths)
            print(json.dumps({"written": len(paths), "paths": [str(path) for path in paths]}, sort_keys=True))
            return 0
        case "llada":
            report = inspect_llada_environment(LLaDADoctorConfig(model_cache=Path(args.model_path)))
            if report.status != "ready":
                payload = report.to_jsonable()
                payload.update({"error": "llada backend blocked"})
                print(json.dumps(payload, sort_keys=True))
                return 77
            try:
                paths = collect_llada_dense_trace(args)
            except torch.cuda.OutOfMemoryError as exc:
                _print_llada_blocked(report.to_jsonable(), "cuda out of memory", str(exc))
                return 77
            except (OSError, RuntimeError, ValueError) as exc:
                _print_llada_blocked(report.to_jsonable(), type(exc).__name__, str(exc))
                return 77
            print(json.dumps({"written": len(paths), "paths": [str(path) for path in paths]}, sort_keys=True))
            return 0
        case unreachable:
            parser.error(f"unsupported backend: {unreachable}")
            return 2

def _label_records(args: argparse.Namespace) -> dict[str, bool | int | str | list[str]]:
    match args.teacher:
        case "current-attention" | "future-attention" | "future-attention-value-norm":
            return label_attention_records(Path(args.records), Path(args.out), teacher=args.teacher).to_jsonable()
        case "gradient":
            return write_gradient_labels(Path(args.records), Path(args.out))
        case "loo":
            return write_loo_labels(Path(args.records), Path(args.out))
        case unreachable:
            raise RecordSchemaError("teacher", "supported Stage-A teacher", str(unreachable))

def _build_student_features(args: argparse.Namespace) -> dict[str, int | str | list[str]]:
    match args.source:
        case "synthetic-smoke":
            return write_synthetic_smoke_feature_artifacts(Path(args.labels), Path(args.out), hidden_dim=DEFAULT_HIDDEN_DIM, prior_dim=DEFAULT_PRIOR_DIM)
        case unreachable:
            raise RecordSchemaError("source", "synthetic-smoke", str(unreachable))

def _build_retention_labels(args: argparse.Namespace) -> dict[str, bool | int | str | list[int]]:
    if bool(args.dry_run):
        payload = dry_run_stagea_retention_label_writer()
        payload.update(_retention_output_base())
        return payload
    payload = write_stagea_retention_label_artifact(
        Path(args.current_attention),
        Path(args.future_attention),
        Path(args.out),
        keep_drop_pairs=tuple(_parse_keep_drop_pair(item) for item in args.keep_drop_pair),
    )
    artifact = load_stagea_label_artifact(Path(args.out))
    return _with_retention_label_context(payload, artifact)

def _build_retention_features(args: argparse.Namespace) -> dict[str, CliJsonValue]:
    match args.source:
        case "synthetic-smoke":
            label_path = Path(args.labels)
            label = load_stagea_label_artifact(label_path)
            output_path = _retention_feature_output_path(Path(args.out), label_path)
            save_stagea_retention_feature_artifact(label, output_path, runtime_feature_state=_synthetic_retention_features_from_label(label))
            payload: dict[str, CliJsonValue] = {"features_written": 1, "path": str(output_path)}
            return _with_retention_feature_context(payload, output_path)
        case "from-stageb-trace":
            return _build_retention_features_from_stageb_trace(Path(args.labels), Path(args.out))
        case "from-stagea-trace":
            return _build_retention_features_from_stagea_trace(Path(args.labels), Path(args.out))
        case unreachable:
            raise RecordSchemaError("source", "synthetic-smoke|from-stageb-trace|from-stagea-trace", str(unreachable))

def _train_retention_student(args: argparse.Namespace) -> dict[str, CliJsonValue]:
    labels = _existing_labels_path(Path(args.labels))
    payload = train_stagea_retention_student(
        labels,
        Path(args.out),
        epochs=int(args.epochs),
        device=str(args.device),
        seed=int(args.seed),
    )
    return _with_retention_feature_context(payload, labels)

def _eval_retention_student(args: argparse.Namespace) -> dict[str, CliJsonValue]:
    labels = _existing_labels_path(Path(args.labels))
    payload = evaluate_stagea_retention_student(Path(args.checkpoint), labels, retention=float(args.retention))
    return _with_retention_feature_context(payload, labels)

def _retention_output_base() -> dict[str, bool | str]:
    return {
        "stage": "A",
        "student_kind": "retention",
        "uses_attention_at_inference": False,
        "uses_current_attention_at_inference": False,
        "uses_fresh_cache_at_inference": False,
        "uses_drift_features_at_inference": False,
    }

def _with_retention_label_context(
    payload: dict[str, bool | int | str],
    artifact: StageATeacherLabelArtifact,
) -> dict[str, bool | int | str | list[int]]:
    result: dict[str, bool | int | str | list[int]] = dict(payload)
    result.update(_retention_output_base())
    result["label_schema"] = STAGEA_RETENTION_LABEL_SCHEMA
    result["candidate_positions"] = [item.position for item in artifact.candidate_positions]
    return result

def _with_retention_feature_context(
    payload: dict[str, CliJsonValue],
    labels: Path,
) -> dict[str, CliJsonValue]:
    batches = load_stagea_retention_feature_batches(labels)
    result: dict[str, CliJsonValue] = dict(payload)
    result.update(_retention_output_base())
    result["label_schema"] = STAGEA_RETENTION_LABEL_SCHEMA
    result["feature_schema"] = STAGEA_RETENTION_FEATURE_SCHEMA
    result["checkpoint_schema"] = STAGEA_RETENTION_STUDENT_SCHEMA
    result["feature_contract"] = list(RETENTION_FEATURE_CONTRACT)
    result["candidate_positions"] = [int(item) for item in batches[0].features.candidate_positions.tolist()]
    return result

def _retention_feature_output_path(out: Path, label_path: Path) -> Path:
    if out.suffix == ".pt":
        return out
    return out / label_path.name

def _build_retention_features_from_stageb_trace(trace_dir: Path, out_dir: Path) -> dict[str, CliJsonValue]:
    from .stageb_refresh_records import load_stageb_refresh_artifact
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_files = sorted(trace_dir.glob("*.pt"))
    if not pt_files:
        raise RecordSchemaError("trace_dir", "at least one .pt trace record", str(trace_dir))
    written = 0
    errors = 0
    for pt_file in pt_files:
        try:
            record = load_stageb_refresh_artifact(pt_file)
            batch = build_retention_features_from_stageb_record(record)
            out_path = out_dir / pt_file.name
            save_retention_feature_batch_direct(batch, out_path)
            written += 1
        except Exception:
            errors += 1
    return {"features_written": written, "features_skipped": errors, "source": "from-stageb-trace"}


def _build_retention_features_from_stagea_trace(trace_dir: Path, out_dir: Path) -> dict[str, CliJsonValue]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_files = sorted(trace_dir.glob("*.pt"))
    if not pt_files:
        raise RecordSchemaError("trace_dir", "at least one .pt trace record", str(trace_dir))
    written = 0
    errors = 0
    for pt_file in pt_files:
        try:
            label = load_stagea_label_artifact(pt_file)
            batch = build_retention_features_from_stagea_record(label)
            out_path = out_dir / pt_file.name
            save_retention_feature_batch_direct(batch, out_path)
            written += 1
        except Exception:
            errors += 1
    return {"features_written": written, "features_skipped": errors, "source": "from-stagea-trace"}


def _existing_labels_path(path: Path) -> Path:
    if not path.exists():
        raise RecordSchemaError("labels", "existing retention feature file or directory", str(path))
    return path

def _synthetic_retention_features_from_label(label: StageATeacherLabelArtifact) -> StageARetentionFeatures:
    seq_len = int(label.input_ids.numel())
    if seq_len <= 0:
        raise RecordSchemaError("input_ids", "non-empty", "empty")
    active_positions = tuple(int(item) for item in label.protected_active_positions.tolist())
    if not active_positions:
        raise RecordSchemaError("protected_active_positions", "non-empty", "empty")
    candidates = torch.tensor(tuple(item.position for item in label.candidate_positions), dtype=torch.long)
    layers = torch.tensor(label.layer_indices, dtype=torch.long)
    frontier = torch.tensor(
        [min(abs(int(candidate) - active) for active in active_positions) / float(seq_len) for candidate in candidates.tolist()],
        dtype=torch.float32,
    )
    absolute = candidates.to(dtype=torch.float32) / float(seq_len)
    age = (layers.to(dtype=torch.float32) + float(label.decision_step + 1)).unsqueeze(1).expand(layers.numel(), candidates.numel())
    proxy = ((torch.reciprocal(age + 1.0) + (1.0 - frontier).unsqueeze(0) + (1.0 - absolute).unsqueeze(0)) / 3.0).clamp(0.0, 1.0)
    values = torch.stack(
        (
            proxy,
            torch.zeros_like(proxy),
            torch.zeros_like(proxy),
            frontier.unsqueeze(0).expand_as(proxy),
            age,
            torch.zeros_like(proxy),
            absolute.unsqueeze(0).expand_as(proxy),
            torch.full_like(proxy, float(label.block_index)),
        ),
        dim=-1,
    )
    return StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=layers,
        candidate_positions=candidates,
        source_metadata={
            "importance_proxy_source": "normalized_inverse_age_frontier_absolute_position",
            "importance_variance_source": "unavailable_zero",
            "importance_slope_source": "unavailable_zero",
            "frontier_distance_source": "protected_active_positions_normalized_by_seq_len",
            "cache_age_source": "synthetic_decision_step",
            "last_refresh_step_source": "unavailable_zero_normalized_by_decision_step",
            "absolute_position_source": "candidate_position_normalized_by_seq_len",
        },
    )

def _parse_keep_drop_pair(raw: str) -> tuple[int, int]:
    parts = raw.split(":", maxsplit=1)
    if len(parts) != 2:
        raise RecordSchemaError("keep_drop_pair", "KEEP:DROP absolute positions", raw)
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise RecordSchemaError("keep_drop_pair", "integer KEEP:DROP absolute positions", raw) from exc

def _print_llada_blocked(report: dict, reason: str, detail: str) -> None:
    blockers = list(report.get("blockers", []))
    blockers.append(f"{reason}: {detail}")
    report.update({"status": "blocked", "error": "llada backend blocked", "blockers": blockers})
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
