from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .records import RecordSchemaError, TeacherLabelArtifact, load_teacher_artifact
from .teachers import topk_keep_mask, validate_retention


@dataclass(frozen=True, slots=True)
class TeacherEvalResult:
    teacher: str
    retention: float
    num_candidates: int
    num_decode_tokens: int
    teacher_retained_mass: float
    prefix_retained_mass: float
    beats_prefix: bool


def evaluate_teacher_artifact(artifact: TeacherLabelArtifact, *, retention: float) -> TeacherEvalResult:
    teacher_mask = topk_keep_mask(artifact.teacher_norm, retention=retention)
    prefix_mask = _prefix_mask_like(artifact.teacher_norm, keep_count=int(teacher_mask[0].sum().item()))
    teacher_mass = float(artifact.teacher_norm.masked_select(teacher_mask).sum(dim=0).item())
    prefix_mass = float(artifact.teacher_norm.masked_select(prefix_mask).sum(dim=0).item())
    return TeacherEvalResult(
        teacher=artifact.teacher_name.value,
        retention=retention,
        num_candidates=int(artifact.candidate_indices.numel()),
        num_decode_tokens=int(artifact.decode_indices.numel()),
        teacher_retained_mass=teacher_mass,
        prefix_retained_mass=prefix_mass,
        beats_prefix=teacher_mass > prefix_mass,
    )


def evaluate_teacher_dir(records_dir: str | Path, *, retention: float) -> dict[str, float | int | str]:
    validate_retention(retention)
    results = [
        evaluate_teacher_artifact(load_teacher_artifact(path), retention=retention)
        for path in sorted(Path(records_dir).glob("*.pt"))
    ]
    if not results:
        raise RecordSchemaError("teacher records", "at least one .pt shard", str(records_dir))
    count = len(results)
    return {
        "teacher": results[0].teacher,
        "retention": retention,
        "count": count,
        "beats_prefix_rate": sum(result.beats_prefix for result in results) / count,
        "teacher_retained_mass": sum(result.teacher_retained_mass for result in results) / count,
        "prefix_retained_mass": sum(result.prefix_retained_mass for result in results) / count,
        "avg_candidates": sum(result.num_candidates for result in results) / count,
        "avg_decode_tokens": sum(result.num_decode_tokens for result in results) / count,
    }


def _prefix_mask_like(scores: torch.Tensor, *, keep_count: int) -> torch.Tensor:
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[:, :keep_count] = True
    return mask
