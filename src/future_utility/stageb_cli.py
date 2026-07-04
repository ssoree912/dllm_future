from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import assert_never

from .records import RecordSchemaError
from .stageb_hidden_student import train_stageb_hidden_student
from .stageb_hidden_student_features import write_stageb_hidden_student_features
from .stageb_real_hidden_student_features import (
    RealHiddenFeatureConfig,
    write_stageb_real_hidden_student_features,
)
from .stageb_refresh_records import load_stageb_refresh_artifact
from .stageb_refresh_teachers import write_finite_refresh_labels


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        match args.command:
            case "inspect-record":
                print(json.dumps(_inspect_record(args), sort_keys=True))
                return 0
            case "label-finite":
                print(json.dumps(_label_finite(args), sort_keys=True))
                return 0
            case "build-hidden-student-features":
                print(json.dumps(_build_hidden_student_features(args), sort_keys=True))
                return 0
            case "build-real-hidden-student-features":
                print(json.dumps(_build_real_hidden_student_features(args), sort_keys=True))
                return 0
            case "train-hidden-student":
                print(json.dumps(_train_hidden_student(args), sort_keys=True))
                return 0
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
    label_finite = subparsers.add_parser("label-finite")
    label_finite.add_argument("--trace", required=True)
    label_finite.add_argument("--out", required=True)
    build_hidden = subparsers.add_parser("build-hidden-student-features")
    build_hidden.add_argument("--labels", required=True)
    build_hidden.add_argument("--out", required=True)
    build_hidden.add_argument("--prior-dim", type=int, default=5)
    build_real_hidden = subparsers.add_parser("build-real-hidden-student-features")
    build_real_hidden.add_argument("--labels", required=True)
    build_real_hidden.add_argument("--out", required=True)
    build_real_hidden.add_argument("--model-path", required=True)
    build_real_hidden.add_argument("--device", default="cuda")
    build_real_hidden.add_argument("--dtype", default="bfloat16")
    build_real_hidden.add_argument("--prior-dim", type=int, default=5)
    train_hidden = subparsers.add_parser("train-hidden-student")
    train_hidden.add_argument("--features", required=True)
    train_hidden.add_argument("--out", required=True)
    train_hidden.add_argument("--epochs", type=int)
    train_hidden.add_argument("--steps", type=int)
    train_hidden.add_argument("--batch-size", type=int, default=1)
    train_hidden.add_argument("--device", default="cpu")
    train_hidden.add_argument("--seed", type=int, default=0)
    return parser


def _inspect_record(args: argparse.Namespace) -> dict[str, float | int | str]:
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


def _build_hidden_student_features(args: argparse.Namespace) -> dict[str, int | str | list[str]]:
    return write_stageb_hidden_student_features(
        Path(args.labels),
        Path(args.out),
        prior_dim=int(args.prior_dim),
    )


def _build_real_hidden_student_features(args: argparse.Namespace) -> dict[str, int | str | list[str]]:
    return write_stageb_real_hidden_student_features(
        RealHiddenFeatureConfig(
            labels=Path(args.labels),
            out=Path(args.out),
            model_path=Path(args.model_path),
            device=str(args.device),
            dtype=str(args.dtype),
            prior_dim=int(args.prior_dim),
        )
    )


def _train_hidden_student(args: argparse.Namespace) -> dict[str, bool | float | int | str | list[int] | list[str]]:
    return train_stageb_hidden_student(
        Path(args.features),
        Path(args.out),
        steps=args.steps,
        epochs=args.epochs,
        batch_size=int(args.batch_size),
        device=str(args.device),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    raise SystemExit(main())
