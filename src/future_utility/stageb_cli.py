from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypeAlias, assert_never

from .records import RecordSchemaError
from .stageb_refresh_eval_types import EvalJsonValue
from .stageb_gradient_teacher import gradient_label_summary, label_gradient_trace
from .stageb_refresh_eval import write_stageb_refresh_eval_report
from .stageb_refresh_proxy import write_proxy_refresh_labels
from .stageb_refresh_records import load_stageb_refresh_artifact
from .stageb_refresh_scheduler import (
    StageBRefreshSchedulerConfig,
    run_refresh_scheduler_from_path,
    write_baseline_status,
)
from .stageb_refresh_student import train_stageb_refresh_student
from .stageb_refresh_teachers import write_finite_refresh_labels
from .stageb_refresh_trace import (
    JsonSummaryValue,
    StageBTraceConfig,
    collect_stageb_refresh_trace,
    inspect_stageb_refresh_trace,
)

InspectRecordSummary = dict[str, float | int | str]
InspectTraceSummary = dict[str, JsonSummaryValue]
RunSchedulerSummaryValue: TypeAlias = (
    bool
    | float
    | int
    | str
    | list[int]
    | list[str]
    | list[list[int]]
    | list[dict[str, bool | float | int | str | list[int] | list[list[int]]]]
)


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        match args.command:
            case "collect-trace":
                print(json.dumps(_collect_trace(args), sort_keys=True))
                return 0
            case "inspect-trace":
                print(json.dumps(_inspect_trace(args), sort_keys=True))
                return 0
            case "inspect-record":
                print(json.dumps(_inspect_record(args), sort_keys=True))
                return 0
            case "label-finite":
                print(json.dumps(_label_finite(args), sort_keys=True))
                return 0
            case "label-gradient":
                print(json.dumps(_label_gradient(args), sort_keys=True))
                return 0
            case "label-proxy":
                print(json.dumps(_label_proxy(args), sort_keys=True))
                return 0
            case "train-student":
                print(json.dumps(_train_student(args), sort_keys=True))
                return 0
            case "run-scheduler":
                print(json.dumps(_run_scheduler(args), sort_keys=True))
                return 0
            case "eval-refresh":
                print(json.dumps(_eval_refresh(args), sort_keys=True))
                return 0
            case "run-baseline":
                payload = _run_baseline(args)
                print(json.dumps(payload, sort_keys=True))
                return 0 if payload["status"] == "baseline_ready" else 3
            case unreachable:
                assert_never(unreachable)
    except RecordSchemaError as exc:
        parser.error(str(exc))
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="future-utility-stageb")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_record = subparsers.add_parser("inspect-record")
    inspect_record.add_argument("path")
    collect_trace = subparsers.add_parser("collect-trace")
    collect_trace.add_argument("--backend", choices=("synthetic",), required=True)
    collect_trace.add_argument("--dataset", required=True)
    collect_trace.add_argument("--limit", type=int, required=True)
    collect_trace.add_argument("--max-new-tokens", type=int, required=True)
    collect_trace.add_argument("--block-length", type=int, required=True)
    collect_trace.add_argument("--policies", nargs="+", required=True)
    collect_trace.add_argument("--out", required=True)
    collect_trace.add_argument("--num-layers", type=int, default=2)
    inspect_trace = subparsers.add_parser("inspect-trace")
    inspect_trace.add_argument("paths", nargs="+")
    label_finite = subparsers.add_parser("label-finite")
    label_finite.add_argument("--trace", required=True)
    label_finite.add_argument("--out", required=True)
    label_gradient = subparsers.add_parser("label-gradient")
    label_gradient.add_argument("--trace", required=True)
    label_gradient.add_argument("--out", required=True)
    label_proxy = subparsers.add_parser("label-proxy")
    label_proxy.add_argument("--trace", required=True)
    label_proxy.add_argument("--out", required=True)
    train_student = subparsers.add_parser("train-student")
    train_student.add_argument("--labels", required=True)
    train_student.add_argument("--features-source", choices=("synthetic-smoke",), required=True)
    train_student.add_argument("--out", required=True)
    train_student.add_argument("--steps", type=int, default=80)
    train_student.add_argument("--device", default="cpu")
    train_student.add_argument("--seed", type=int, default=0)
    run_scheduler = subparsers.add_parser("run-scheduler")
    run_scheduler.add_argument("--trace", required=True)
    run_scheduler.add_argument("--policy", required=True)
    run_scheduler.add_argument("--budget", type=int, required=True)
    run_scheduler.add_argument("--period", type=int, default=0)
    run_scheduler.add_argument("--threshold", type=float, default=0.0)
    run_scheduler.add_argument("--out", required=True)
    run_scheduler.add_argument("--seed", type=int, default=0)
    eval_refresh = subparsers.add_parser("eval-refresh")
    eval_refresh.add_argument("--trace", required=True)
    eval_refresh.add_argument("--labels-root", required=True)
    eval_refresh.add_argument("--scheduler", required=True)
    eval_refresh.add_argument("--out", required=True)
    run_baseline = subparsers.add_parser("run-baseline")
    run_baseline.add_argument("--baseline", required=True)
    run_baseline.add_argument("--repo", required=True)
    run_baseline.add_argument("--out", required=True)
    return parser


def _collect_trace(args: argparse.Namespace) -> dict[str, int | str | list[str]]:
    paths = collect_stageb_refresh_trace(
        StageBTraceConfig(
            dataset_path=Path(args.dataset),
            out_dir=Path(args.out),
            limit=int(args.limit),
            max_new_tokens=int(args.max_new_tokens),
            block_length=int(args.block_length),
            policies=tuple(str(policy) for policy in args.policies),
            num_layers=int(args.num_layers),
        )
    )
    return {
        "stage": "B",
        "backend": str(args.backend),
        "records_written": len(paths),
        "paths": [str(path) for path in paths],
    }


def _inspect_trace(args: argparse.Namespace) -> InspectTraceSummary:
    return inspect_stageb_refresh_trace(tuple(Path(path) for path in args.paths)).to_jsonable()


def _inspect_record(args: argparse.Namespace) -> InspectRecordSummary:
    artifact = load_stageb_refresh_artifact(Path(args.path))
    return {
        "stage": artifact.stage,
        "schema_version": artifact.schema_version,
        "signed_utility_min": float(artifact.utility_raw.min().item()),
        "signed_utility_max": float(artifact.utility_raw.max().item()),
        "candidate_count": len(artifact.candidate_positions),
        "active_query_count": len(artifact.active_query_positions),
    }


def _label_finite(args: argparse.Namespace) -> dict[str, bool | float | int | str | list[str]]:
    return write_finite_refresh_labels(Path(args.trace), Path(args.out))


def _label_gradient(args: argparse.Namespace) -> dict[str, bool | float | int | str]:
    return gradient_label_summary(label_gradient_trace(Path(args.trace), Path(args.out)))


def _label_proxy(args: argparse.Namespace) -> dict[str, bool | float | int | str | list[str]]:
    return write_proxy_refresh_labels(Path(args.trace), Path(args.out))


def _train_student(args: argparse.Namespace) -> dict[str, bool | float | int | str | list[str]]:
    return train_stageb_refresh_student(
        Path(args.labels),
        Path(args.out),
        steps=int(args.steps),
        device=str(args.device),
        features_source=str(args.features_source),
        seed=int(args.seed),
    )


def _run_scheduler(args: argparse.Namespace) -> dict[str, RunSchedulerSummaryValue]:
    report = run_refresh_scheduler_from_path(
        Path(args.trace),
        StageBRefreshSchedulerConfig(
            policy=str(args.policy),
            budget=int(args.budget),
            threshold=float(args.threshold),
            period=int(args.period),
            seed=int(args.seed),
        ),
        Path(args.out),
    )
    return report.to_jsonable()


def _eval_refresh(args: argparse.Namespace) -> dict[str, EvalJsonValue]:
    return write_stageb_refresh_eval_report(
        Path(args.trace),
        Path(args.labels_root),
        Path(args.scheduler),
        Path(args.out),
    )


def _run_baseline(args: argparse.Namespace) -> dict[str, bool | float | int | str | list[str]]:
    return write_baseline_status(
        str(args.baseline),
        Path(args.repo),
        Path(args.out),
    ).to_jsonable()


if __name__ == "__main__":
    raise SystemExit(main())
