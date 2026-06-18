from __future__ import annotations

from pathlib import Path

import torch

from .records import RecordSchemaError
from .student import FutureUtilityScorer
from .teachers import topk_keep_indices, validate_retention
from .train import _load_artifacts


def evaluate_student_dir(
    checkpoint_dir: str | Path,
    labels_dir: str | Path,
    *,
    retention: float,
) -> dict[str, float | int | bool]:
    validate_retention(retention)
    scorer = FutureUtilityScorer.from_pretrained(checkpoint_dir)
    artifacts = _load_artifacts(labels_dir)
    overlaps: list[float] = []
    for artifact in artifacts:
        local_candidates = torch.arange(artifact.candidate_indices.numel(), dtype=torch.long)
        for layer_offset, layer_idx in enumerate(artifact.layer_indices):
            hidden = artifact.hidden_states[layer_offset].unsqueeze(0)
            scores = scorer.forward_layer(layer_idx, hidden, local_candidates)
            student_keep = topk_keep_indices(scores, retention=retention)[0]
            teacher_keep = topk_keep_indices(
                artifact.teacher_norm[layer_offset].unsqueeze(0),
                retention=retention,
            )[0]
            overlaps.append(_overlap(student_keep, teacher_keep))
    if not overlaps:
        raise RecordSchemaError("student eval", "at least one overlap", "empty")
    return {
        "samples": len(artifacts),
        "avg_topk_overlap": sum(overlaps) / len(overlaps),
        "uses_attention_at_inference": False,
    }


def _overlap(left: torch.Tensor, right: torch.Tensor) -> float:
    left_set = {int(item) for item in left.tolist()}
    right_set = {int(item) for item in right.tolist()}
    if not right_set:
        raise RecordSchemaError("teacher keep set", "non-empty", "empty")
    return len(left_set & right_set) / len(right_set)
