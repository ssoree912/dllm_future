from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import torch

from .records import RecordSchemaError
from .stagea_records import StageATeacherLabelArtifact, load_stagea_label_artifact, save_stagea_label_artifact

STAGEA_RETENTION_LABEL_SCHEMA: Final = "stagea_retention_labels_v1"


def build_stagea_retention_label_artifact(
    current_attention_artifact: StageATeacherLabelArtifact,
    future_attention_artifact: StageATeacherLabelArtifact,
    *,
    keep_drop_pairs: Sequence[tuple[int, int]],
) -> StageATeacherLabelArtifact:
    _expect_compatible_artifacts(current_attention_artifact, future_attention_artifact)
    if not keep_drop_pairs:
        raise RecordSchemaError("keep_drop_pairs", "at least one keep/drop pair", "empty")

    current_by_position = _position_to_index(current_attention_artifact)
    future_by_position = _position_to_index(future_attention_artifact)
    utility = torch.zeros_like(current_attention_artifact.utility_raw, dtype=torch.float32)
    observed = torch.zeros_like(current_attention_artifact.observed_mask, dtype=torch.bool)

    for keep_position, drop_position in keep_drop_pairs:
        keep_index = _candidate_index(current_by_position, keep_position, "KEEP")
        drop_index = _candidate_index(future_by_position, drop_position, "DROP")
        pair_observed = (
            current_attention_artifact.observed_mask[:, keep_index]
            & future_attention_artifact.observed_mask[:, drop_index]
        )
        pair_value = future_attention_artifact.utility_raw[:, drop_index].to(torch.float32) - current_attention_artifact.utility_raw[:, keep_index].to(torch.float32)
        utility[:, keep_index] = utility[:, keep_index] + torch.where(pair_observed, pair_value, torch.zeros_like(pair_value))
        observed[:, keep_index] = observed[:, keep_index] | pair_observed

    if not bool(observed.any()):
        raise RecordSchemaError("observed_mask", "at least one observed keep/drop label", "all false")

    return StageATeacherLabelArtifact(
        sample_id=current_attention_artifact.sample_id,
        dataset_name=current_attention_artifact.dataset_name,
        split=current_attention_artifact.split,
        model_name=current_attention_artifact.model_name,
        decoding_config_hash=current_attention_artifact.decoding_config_hash,
        input_ids=current_attention_artifact.input_ids,
        prompt_len=current_attention_artifact.prompt_len,
        block_index=current_attention_artifact.block_index,
        decision_step=current_attention_artifact.decision_step,
        candidate_scope=current_attention_artifact.candidate_scope,
        candidate_positions=current_attention_artifact.candidate_positions,
        protected_prompt_positions=current_attention_artifact.protected_prompt_positions,
        protected_active_positions=current_attention_artifact.protected_active_positions,
        decision_protocol=current_attention_artifact.decision_protocol,
        horizon_events=current_attention_artifact.horizon_events,
        layer_indices=current_attention_artifact.layer_indices,
        teacher_name=STAGEA_RETENTION_LABEL_SCHEMA,
        utility_raw=utility,
        utility_normalized=_normalize_observed(utility, observed),
        observed_mask=observed,
        valid_layer_flags=observed.any(dim=1),
        raw_scale_summary=_raw_scale_summary(utility, observed),
        cost_metadata=_retention_cost_metadata(current_attention_artifact, future_attention_artifact, len(keep_drop_pairs)),
        coverage_metadata={"observed_fraction": float(observed.to(dtype=torch.float32).mean().item())},
    )


def write_stagea_retention_label_artifact(
    current_attention: str | Path,
    future_attention: str | Path,
    out: str | Path,
    *,
    keep_drop_pairs: Sequence[tuple[int, int]],
) -> dict[str, int | str]:
    artifact = build_stagea_retention_label_artifact(
        load_stagea_label_artifact(current_attention),
        load_stagea_label_artifact(future_attention),
        keep_drop_pairs=keep_drop_pairs,
    )
    save_stagea_label_artifact(artifact, out)
    return {"label_schema": STAGEA_RETENTION_LABEL_SCHEMA, "labels_written": 1, "path": str(out)}


def dry_run_stagea_retention_label_writer() -> dict[str, bool | str]:
    return {
        "label_schema": STAGEA_RETENTION_LABEL_SCHEMA,
        "training_only": True,
        "uses_attention_at_inference": False,
    }


def _expect_compatible_artifacts(current: StageATeacherLabelArtifact, future: StageATeacherLabelArtifact) -> None:
    checks = (
        ("sample_id", current.sample_id, future.sample_id),
        ("decoding_config_hash", current.decoding_config_hash, future.decoding_config_hash),
        ("input_ids", tuple(current.input_ids.tolist()), tuple(future.input_ids.tolist())),
        ("layer_indices", current.layer_indices, future.layer_indices),
    )
    for name, left, right in checks:
        if left != right:
            raise RecordSchemaError(name, "matching current/future attention artifacts", str(right))
    if tuple(item.position for item in current.candidate_positions) != tuple(item.position for item in future.candidate_positions):
        raise RecordSchemaError("candidate_positions", "matching current/future positions", "mismatch")


def _position_to_index(artifact: StageATeacherLabelArtifact) -> dict[int, int]:
    return {candidate.position: index for index, candidate in enumerate(artifact.candidate_positions)}


def _candidate_index(indices: dict[int, int], position: int, role: str) -> int:
    if position not in indices:
        raise RecordSchemaError(f"{role}_position", "candidate absolute position", str(position))
    return indices[position]


def _normalize_observed(utility: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    masked = utility.masked_fill(~observed, -torch.inf)
    normalized = torch.softmax(masked, dim=1)
    return torch.where(observed, normalized, torch.zeros_like(normalized))


def _raw_scale_summary(utility: torch.Tensor, observed: torch.Tensor) -> dict[str, float]:
    values = utility.masked_select(observed)
    return {"min": float(values.min().item()), "max": float(values.max().item()), "mean": float(values.mean().item())}


def _retention_cost_metadata(
    current: StageATeacherLabelArtifact,
    future: StageATeacherLabelArtifact,
    pair_count: int,
) -> dict[str, bool | float | int | str]:
    return {
        "retention_label_schema": STAGEA_RETENTION_LABEL_SCHEMA,
        "current_attention_teacher": current.teacher_name,
        "future_attention_teacher": future.teacher_name,
        "keep_drop_pair_count": pair_count,
        "training_only_label_provenance": True,
        "uses_attention_at_inference": False,
    }
