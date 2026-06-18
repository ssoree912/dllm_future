from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cache_budget import D2CACHE_DEFAULT_KEEP_COUNT
from .evaluate_ablation import LayerPolicy
from .evaluate_budget_ablation import (
    BudgetAblationConfig,
    budget_summaries_to_jsonable,
    evaluate_budget_ablation,
)


def main() -> int:
    args = _parser().parse_args()
    config = BudgetAblationConfig(
        labels_root=Path(args.labels_root),
        model_path=args.model_path,
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        limit=args.limit,
        keep_count=args.keep_count,
        seed=args.seed,
        layer_policy=LayerPolicy(args.layer_policy),
    )
    payload = budget_summaries_to_jsonable(
        evaluate_budget_ablation(config),
        layer_policy=config.layer_policy,
    )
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
    parser = argparse.ArgumentParser(prog="python -m future_utility.eval_budget_ablation_cli")
    parser.add_argument("--labels-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--keep-count", type=int, default=D2CACHE_DEFAULT_KEEP_COUNT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer-policy", choices=[policy.value for policy in LayerPolicy], default=LayerPolicy.MEAN.value)
    parser.add_argument("--out")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
