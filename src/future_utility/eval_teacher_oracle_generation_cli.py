from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cache_budget import D2CACHE_DEFAULT_KEEP_COUNT
from .eval_teacher_oracle_generation import (
    TeacherOracleGenerationConfig,
    evaluate_teacher_oracle_generation,
)
from .evaluate_ablation import LayerPolicy


def main() -> int:
    args = _parser().parse_args()
    config = TeacherOracleGenerationConfig(
        dataset_path=Path(args.dataset),
        model_path=args.model_path,
        model_name=args.model_name,
        method=args.method,
        labels_dir=Path(args.labels_dir) if args.labels_dir else None,
        device=args.device,
        dtype=args.dtype,
        attention_impl=args.attention_impl,
        limit=args.limit,
        keep_count=args.keep_count,
        layer_policy=LayerPolicy(args.layer_policy),
        max_new_tokens=args.max_new_tokens,
        block_length=args.block_length,
        out_samples=Path(args.out_samples) if args.out_samples else None,
    )
    payload = evaluate_teacher_oracle_generation(config).to_jsonable()
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}")
    else:
        print(text)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m future_utility.eval_teacher_oracle_generation_cli")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", default="LLaDA-8B-Base")
    parser.add_argument("--method", choices=["full_origin", "attention", "gradient", "loo"], required=True)
    parser.add_argument("--labels-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attention-impl", default="sdpa")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--keep-count", type=int, default=D2CACHE_DEFAULT_KEEP_COUNT)
    parser.add_argument("--layer-policy", choices=[policy.value for policy in LayerPolicy], default=LayerPolicy.MEAN.value)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--block-length", type=int, default=256)
    parser.add_argument("--out")
    parser.add_argument("--out-samples")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
