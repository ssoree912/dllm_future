from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate_ablation import (
    AblationEvalConfig,
    LayerPolicy,
    ablation_summaries_to_jsonable,
    evaluate_ablation,
)
from .evaluate_student import evaluate_student_dir
from .evaluate_teachers import evaluate_teacher_dir
from .label_attention import label_attention_records
from .label_gradient import label_gradient_records
from .label_loo import label_loo_records
from .llada_env import inspect_llada_environment
from .dataset_sampling import write_sampled_jsonl
from .oracle_decode import OracleDecodeConfig, collect_oracle_records
from .oracle_records import load_oracle_record
from .records import RecordSchemaError
from .teachers import RetentionRangeError, TeacherName
from .train import StudentTrainConfig, train_student_from_dir


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    match args.command:
        case "doctor-llada":
            report = inspect_llada_environment()
            print(json.dumps(report.to_jsonable(), sort_keys=True))
            return 0
        case "collect-oracle":
            storage = "full" if args.debug_save_activations else args.storage
            if storage == "full":
                print(
                    "warning: --storage full persists full per-sample key/value states "
                    "(the dominant on-disk size); use only for debugging.",
                    file=sys.stderr,
                )
            try:
                paths = collect_oracle_records(
                    dataset_path=Path(args.dataset),
                    output_dir=Path(args.out),
                    config=OracleDecodeConfig(
                        backend=args.backend,
                        model_path=args.model_path,
                        model_name=args.model_name,
                        device=args.device,
                        dtype=args.dtype,
                        attention_impl=args.attention_impl,
                        sampling_strategy=args.sampling_strategy,
                        sampling_seed=int(args.sampling_seed),
                        max_decode_tokens=int(args.max_decode_tokens),
                        layer_indices=tuple(range(int(args.num_layers))),
                        hidden_dim=int(args.hidden_dim),
                        num_heads=int(args.num_heads),
                        storage=storage,
                    ),
                    limit=int(args.limit),
                )
            except RecordSchemaError as exc:
                parser.error(str(exc))
            print(f"wrote {len(paths)} oracle record(s) to {args.out}")
            return 0
        case "sample-jsonl":
            try:
                count = write_sampled_jsonl(
                    source_path=Path(args.dataset),
                    output_path=Path(args.out),
                    limit=int(args.limit),
                    strategy=args.sampling_strategy,
                    seed=int(args.sampling_seed),
                )
            except RecordSchemaError as exc:
                parser.error(str(exc))
            print(f"wrote {count} sampled row(s) to {args.out}")
            return 0
        case "inspect-record":
            record = load_oracle_record(Path(args.path))
            payload = {
                "sample_id": record.sample_id,
                "candidates": int(record.candidate_indices.numel()),
                "decode_tokens": int(record.decode_indices.numel()),
                "layers": list(record.layer_indices),
                "full_kv_oracle": record.metadata.get("full_kv_oracle", False),
            }
            print(json.dumps(payload, sort_keys=True))
            return 0
        case "label":
            teacher = TeacherName(args.teacher)
            try:
                match teacher:
                    case TeacherName.ATTENTION:
                        paths = label_attention_records(Path(args.records), Path(args.out))
                    case TeacherName.GRADIENT:
                        paths = label_gradient_records(Path(args.records), Path(args.out))
                    case TeacherName.LOO:
                        paths = label_loo_records(
                            Path(args.records),
                            Path(args.out),
                            group_size=int(args.loo_group_size),
                        )
            except RecordSchemaError as exc:
                parser.error(str(exc))
            print(f"wrote {len(paths)} {teacher.value} label(s) to {args.out}")
            return 0
        case "eval-teacher":
            try:
                metrics = evaluate_teacher_dir(Path(args.records), retention=float(args.retention))
            except (RecordSchemaError, RetentionRangeError) as exc:
                parser.error(str(exc))
            print(json.dumps(metrics, sort_keys=True))
            return 0
        case "eval-ablation":
            try:
                retentions = tuple(float(item) for item in args.retention)
                layer_policy = LayerPolicy(args.layer_policy)
                summaries = evaluate_ablation(
                    AblationEvalConfig(
                        labels_root=Path(args.labels_root),
                        model_path=args.model_path,
                        model_name=args.model_name,
                        device=args.device,
                        dtype=args.dtype,
                        limit=int(args.limit),
                        retentions=retentions,
                        seed=int(args.seed),
                        layer_policy=layer_policy,
                    )
                )
            except (RecordSchemaError, RetentionRangeError) as exc:
                parser.error(str(exc))
            print(
                json.dumps(
                    ablation_summaries_to_jsonable(summaries, layer_policy=layer_policy),
                    sort_keys=True,
                )
            )
            return 0
        case "train-student":
            try:
                metrics = train_student_from_dir(
                    Path(args.labels),
                    Path(args.out),
                    config=StudentTrainConfig(
                        steps=int(args.steps),
                        lr=float(args.lr),
                        scorer_dim=int(args.scorer_dim),
                    ),
                )
            except RecordSchemaError as exc:
                parser.error(str(exc))
            print(json.dumps(metrics, sort_keys=True))
            return 0
        case "eval-student":
            try:
                metrics = evaluate_student_dir(
                    Path(args.checkpoint),
                    Path(args.labels),
                    retention=float(args.retention),
                )
            except (RecordSchemaError, RetentionRangeError) as exc:
                parser.error(str(exc))
            print(json.dumps(metrics, sort_keys=True))
            return 0
        case unreachable:
            parser.error(f"unsupported command: {unreachable}")
            return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="future-utility-oracle")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor-llada")
    collect = subparsers.add_parser("collect-oracle")
    collect.add_argument("--backend", choices=["synthetic", "llada"], default="synthetic")
    collect.add_argument("--model-path", default="synthetic://full-kv-oracle")
    collect.add_argument("--model-name", default="synthetic-full-kv-oracle")
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--dtype", default="bfloat16")
    collect.add_argument("--attention-impl", default="eager")
    collect.add_argument(
        "--sampling-strategy",
        choices=["first", "representative", "balanced"],
        default="representative",
    )
    collect.add_argument("--sampling-seed", type=int, default=42)
    collect.add_argument("--dataset", required=True)
    collect.add_argument("--limit", type=int, required=True)
    collect.add_argument("--out", required=True)
    collect.add_argument("--max-decode-tokens", type=int, default=2)
    collect.add_argument("--num-layers", type=int, default=1)
    collect.add_argument("--hidden-dim", type=int, default=4)
    collect.add_argument("--num-heads", type=int, default=2)
    collect.add_argument("--storage", choices=["compact", "full"], default="compact")
    collect.add_argument(
        "--debug-save-activations",
        action="store_true",
        help="alias for --storage full; persists full per-sample key/value states (large).",
    )
    sample_jsonl = subparsers.add_parser("sample-jsonl")
    sample_jsonl.add_argument("--dataset", required=True)
    sample_jsonl.add_argument("--limit", type=int, required=True)
    sample_jsonl.add_argument("--out", required=True)
    sample_jsonl.add_argument(
        "--sampling-strategy",
        choices=["first", "representative", "balanced"],
        default="representative",
    )
    sample_jsonl.add_argument("--sampling-seed", type=int, default=42)
    inspect_cmd = subparsers.add_parser("inspect-record")
    inspect_cmd.add_argument("path")
    label = subparsers.add_parser("label")
    label.add_argument("--teacher", choices=[name.value for name in TeacherName], required=True)
    label.add_argument("--records", required=True)
    label.add_argument("--out", required=True)
    label.add_argument("--loo-group-size", type=int, default=1)
    eval_teacher = subparsers.add_parser("eval-teacher")
    eval_teacher.add_argument("--records", required=True)
    eval_teacher.add_argument("--retention", type=float, required=True)
    eval_ablation = subparsers.add_parser("eval-ablation")
    eval_ablation.add_argument("--labels-root", required=True)
    eval_ablation.add_argument("--model-path", default="GSAI-ML/LLaDA-8B-Base")
    eval_ablation.add_argument("--model-name", default="LLaDA-8B-Base")
    eval_ablation.add_argument("--device", default="cuda")
    eval_ablation.add_argument("--dtype", default="bfloat16")
    eval_ablation.add_argument("--limit", type=int, default=3)
    eval_ablation.add_argument("--retention", action="append", required=True)
    eval_ablation.add_argument("--seed", type=int, default=42)
    eval_ablation.add_argument(
        "--layer-policy",
        choices=[policy.value for policy in LayerPolicy],
        default=LayerPolicy.MEAN.value,
        help="teacher layer aggregation for one sequence-level keep set (default: mean)",
    )
    train_student = subparsers.add_parser("train-student")
    train_student.add_argument("--labels", required=True)
    train_student.add_argument("--out", required=True)
    train_student.add_argument("--steps", type=int, default=100)
    train_student.add_argument("--lr", type=float, default=0.05)
    train_student.add_argument("--scorer-dim", type=int, default=32)
    eval_student = subparsers.add_parser("eval-student")
    eval_student.add_argument("--checkpoint", required=True)
    eval_student.add_argument("--labels", required=True)
    eval_student.add_argument("--retention", type=float, required=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
