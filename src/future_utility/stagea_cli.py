from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .llada_env import LLaDADoctorConfig, inspect_llada_environment
from .records import RecordSchemaError
from .stagea_attention import attach_synthetic_attention, label_attention_records
from .stagea_cli_parser import build_stagea_parser
from .stagea_eval import StageAEvalConfig, write_stagea_eval
from .stagea_llada_trace import collect_llada_dense_trace
from .stagea_loo import write_gradient_labels, write_loo_labels
from .stagea_student import evaluate_stagea_student, train_stagea_student
from .stagea_student import DEFAULT_HIDDEN_DIM, DEFAULT_PRIOR_DIM
from .stagea_student_features import write_synthetic_smoke_feature_artifacts
from .stagea_trace import SyntheticTraceConfig, collect_synthetic_dense_trace, inspect_trace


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

def _print_llada_blocked(report: dict, reason: str, detail: str) -> None:
    blockers = list(report.get("blockers", []))
    blockers.append(f"{reason}: {detail}")
    report.update({"status": "blocked", "error": "llada backend blocked", "blockers": blockers})
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
