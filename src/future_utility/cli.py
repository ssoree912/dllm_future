from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .student import FutureUtilityScorer
from .teachers import (
    TeacherName,
    RetentionRangeError,
    build_attention_teacher,
    build_gradient_teacher,
    build_loo_teacher,
    topk_keep_indices,
    validate_retention,
)

JsonValue = bool | float | int | str | list[float] | list[int] | list[list[float]] | list[list[int]]


@dataclass(frozen=True, slots=True)
class SmokeResult:
    teacher: TeacherName
    retention: float
    teacher_scores: torch.Tensor
    student_scores: torch.Tensor
    keep_indices: torch.Tensor
    scorer_roundtrip: bool

    def payload(self) -> dict[str, JsonValue]:
        return {
            "teacher": self.teacher.value,
            "retention": self.retention,
            "teacher_scores": self.teacher_scores.tolist(),
            "student_scores": self.student_scores.tolist(),
            "keep_indices": self.keep_indices.tolist(),
            "scorer_roundtrip": self.scorer_roundtrip,
            "uses_attention_at_inference": False,
        }


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    match args.command:
        case "smoke":
            retention = float(args.retention)
            try:
                validate_retention(retention)
            except RetentionRangeError as exc:
                parser.error(str(exc))
            result = run_smoke(TeacherName(args.teacher), retention)
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result.payload(), indent=2))
            print(f"wrote {out_path}")
            return 0
        case "inspect":
            try:
                payload = json.loads(Path(args.path).read_text())
            except FileNotFoundError:
                parser.error(f"artifact not found: {args.path}")
            print(f"teacher={payload['teacher']}")
            print(f"retention={payload['retention']}")
            print(f"keep_indices={payload['keep_indices']}")
            return 0
        case unreachable:
            raise ValueError(f"unsupported command: {unreachable}")


def run_smoke(teacher: TeacherName, retention: float) -> SmokeResult:
    torch.manual_seed(0)
    hidden_states = torch.tensor(
        [[[0.0, 0.0, 0.2], [0.4, 0.1, 0.0], [2.0, 1.0, 0.5], [0.1, 0.3, 0.0]]],
        dtype=torch.float32,
    )
    candidates = torch.arange(hidden_states.size(1), dtype=torch.long)
    teacher_scores = _teacher_fixture(teacher, candidates)
    scorer = FutureUtilityScorer(hidden_dim=hidden_states.size(-1), scorer_dim=16, layer_indices=(0,))
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.05)
    for _step in range(80):
        optimizer.zero_grad(set_to_none=True)
        pred = scorer.forward_layer(0, hidden_states, candidates)
        loss = F.mse_loss(F.softmax(pred, dim=-1), teacher_scores.normalized)
        loss.backward()
        optimizer.step()
    with tempfile.TemporaryDirectory() as model_dir:
        scorer.save_pretrained(model_dir)
        scorer = FutureUtilityScorer.from_pretrained(model_dir)
    with torch.no_grad():
        student_scores = scorer.forward_layer(0, hidden_states, candidates)
    keep_indices = topk_keep_indices(student_scores, retention=retention)
    return SmokeResult(
        teacher=teacher,
        retention=retention,
        teacher_scores=teacher_scores.normalized.detach().cpu(),
        student_scores=student_scores.detach().cpu(),
        keep_indices=keep_indices.detach().cpu(),
        scorer_roundtrip=True,
    )


def _teacher_fixture(teacher: TeacherName, candidates: torch.Tensor):
    weights = torch.tensor([1.0, 2.0], dtype=torch.float32)
    match teacher:
        case TeacherName.ATTENTION:
            attention = torch.tensor(
                [
                    [
                        [[0.1, 0.6, 0.2, 0.1], [0.0, 0.5, 0.4, 0.1]],
                        [[0.2, 0.1, 0.6, 0.1], [0.3, 0.1, 0.5, 0.1]],
                    ]
                ],
                dtype=torch.float32,
            )
            return build_attention_teacher(attention, candidates, token_weights=weights)
        case TeacherName.GRADIENT:
            key_grads = torch.zeros((1, 2, 4, 2), dtype=torch.float32)
            value_grads = torch.zeros_like(key_grads)
            key_grads[0, :, 2, :] = 2.0
            value_grads[0, :, 1, :] = 1.0
            return build_gradient_teacher(key_grads, value_grads, candidates, token_weights=weights)
        case TeacherName.LOO:
            divergence = torch.tensor(
                [[[0.0, 0.3, 0.7, 0.1], [0.0, 0.1, 0.9, 0.2]]],
                dtype=torch.float32,
            )
            return build_loo_teacher(divergence, candidates, token_weights=weights)
        case unreachable:
            raise ValueError(f"unsupported teacher: {unreachable}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="future-utility")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--teacher", choices=[name.value for name in TeacherName], required=True)
    smoke.add_argument("--retention", type=float, required=True)
    smoke.add_argument("--out", required=True)
    inspect_cmd = subparsers.add_parser("inspect")
    inspect_cmd.add_argument("path")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
