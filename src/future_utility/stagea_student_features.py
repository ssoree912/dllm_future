from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch

from .records import ArtifactValue, RecordSchemaError, load_artifact_payload
from .stagea_record_payloads import artifact_from_payload
from .stagea_records import STAGEA_SCHEMA_VERSION, StageATeacherLabelArtifact

STAGEA_STUDENT_FEATURE_SCHEMA: Final = "stagea_student_features_v1"
FEATURE_SCHEMA_KEY: Final = "student_feature_schema"
EXPLICIT_HIDDEN_KEYS: Final = ("candidate_hidden", "active_summary")


@dataclass(frozen=True, slots=True)
class StageAStudentFeatures:
    candidate_hidden: torch.Tensor
    active_summary: torch.Tensor
    scalar_priors: torch.Tensor
    layer_indices: torch.Tensor


@dataclass(frozen=True, slots=True)
class StageAStudentFeatureBatch:
    features: StageAStudentFeatures
    utility_raw: torch.Tensor
    observed_mask: torch.Tensor


def build_stagea_student_features(
    artifact: StageATeacherLabelArtifact,
    *,
    hidden_dim: int,
    prior_dim: int,
    candidate_hidden: torch.Tensor | None = None,
    active_summary: torch.Tensor | None = None,
) -> StageAStudentFeatures:
    if candidate_hidden is None:
        raise RecordSchemaError("candidate_hidden", "explicit current-state hidden tensor", "missing")
    if active_summary is None:
        raise RecordSchemaError("active_summary", "explicit current-state hidden tensor", "missing")
    candidates = torch.tensor(tuple(item.position for item in artifact.candidate_positions), dtype=torch.long)
    scalar_priors = _scalar_priors(artifact, candidates, prior_dim)
    layers = torch.tensor(artifact.layer_indices, dtype=torch.long)
    expanded_priors = scalar_priors.unsqueeze(0).repeat(len(artifact.layer_indices), 1, 1)
    features = StageAStudentFeatures(candidate_hidden, active_summary, expanded_priors, layers)
    validate_stagea_student_features(features, hidden_dim=hidden_dim, prior_dim=prior_dim)
    return features


def validate_stagea_student_features(features: StageAStudentFeatures, *, hidden_dim: int, prior_dim: int) -> None:
    candidate_hidden = features.candidate_hidden
    active_summary = features.active_summary
    scalar_priors = features.scalar_priors
    layer_indices = features.layer_indices
    if candidate_hidden.dim() != 3 or candidate_hidden.size(-1) != hidden_dim:
        raise RecordSchemaError("candidate_hidden", f"rank 3 [..., {hidden_dim}]", tuple(candidate_hidden.shape))
    if active_summary.shape != (candidate_hidden.size(0), hidden_dim):
        raise RecordSchemaError("active_summary", str((candidate_hidden.size(0), hidden_dim)), tuple(active_summary.shape))
    if scalar_priors.shape != (candidate_hidden.size(0), candidate_hidden.size(1), prior_dim):
        raise RecordSchemaError("scalar_priors", str((candidate_hidden.size(0), candidate_hidden.size(1), prior_dim)), tuple(scalar_priors.shape))
    if layer_indices.shape != (candidate_hidden.size(0),):
        raise RecordSchemaError("layer_indices", str((candidate_hidden.size(0),)), tuple(layer_indices.shape))
    for name, tensor in (
        ("candidate_hidden", candidate_hidden),
        ("active_summary", active_summary),
        ("scalar_priors", scalar_priors),
    ):
        if not torch.is_floating_point(tensor):
            raise RecordSchemaError(name, "floating tensor", str(tensor.dtype))


def load_stagea_student_feature_batch(path: str | Path, *, hidden_dim: int, prior_dim: int) -> StageAStudentFeatureBatch:
    payload = load_artifact_payload(path)
    _validate_feature_schema(payload)
    artifact = artifact_from_payload(payload)
    _validate_training_artifact(artifact)
    features = build_stagea_student_features(
        artifact,
        hidden_dim=hidden_dim,
        prior_dim=prior_dim,
        candidate_hidden=_required_tensor(payload, EXPLICIT_HIDDEN_KEYS[0]),
        active_summary=_required_tensor(payload, EXPLICIT_HIDDEN_KEYS[1]),
    )
    return StageAStudentFeatureBatch(features=features, utility_raw=artifact.utility_raw, observed_mask=artifact.observed_mask)


def load_stagea_student_feature_batches(root: str | Path, *, hidden_dim: int, prior_dim: int) -> tuple[StageAStudentFeatureBatch, ...]:
    batches = tuple(load_stagea_student_feature_batch(path, hidden_dim=hidden_dim, prior_dim=prior_dim) for path in _pt_paths(Path(root)))
    if not batches:
        raise RecordSchemaError("labels", "at least one Stage-A student feature .pt", str(root))
    return batches


def save_stagea_student_feature_artifact(
    artifact: StageATeacherLabelArtifact,
    path: str | Path,
    *,
    candidate_hidden: torch.Tensor,
    active_summary: torch.Tensor,
    hidden_dim: int,
    prior_dim: int,
) -> None:
    features = build_stagea_student_features(
        artifact,
        hidden_dim=hidden_dim,
        prior_dim=prior_dim,
        candidate_hidden=candidate_hidden,
        active_summary=active_summary,
    )
    payload = artifact.to_payload()
    payload.update(
        {
            FEATURE_SCHEMA_KEY: STAGEA_STUDENT_FEATURE_SCHEMA,
            EXPLICIT_HIDDEN_KEYS[0]: features.candidate_hidden.detach().cpu(),
            EXPLICIT_HIDDEN_KEYS[1]: features.active_summary.detach().cpu(),
        }
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def write_synthetic_smoke_feature_artifacts(
    labels: str | Path,
    out: str | Path,
    *,
    hidden_dim: int,
    prior_dim: int,
) -> dict[str, int | str | list[str]]:
    output_dir = Path(out)
    written: list[Path] = []
    for label_path in _pt_paths(Path(labels)):
        payload = load_artifact_payload(label_path)
        artifact = artifact_from_payload(payload)
        _validate_training_artifact(artifact)
        if str(artifact.cost_metadata.get("oracle_mode", "dense_semi_ar_rollout")) != "dense_semi_ar_rollout":
            raise RecordSchemaError("oracle_mode", "dense_semi_ar_rollout", str(artifact.cost_metadata.get("oracle_mode")))
        feature_path = output_dir / f"{Path(label_path).stem}-student-features.pt"
        save_stagea_student_feature_artifact(
            artifact,
            feature_path,
            candidate_hidden=_synthetic_candidate_hidden(artifact, hidden_dim),
            active_summary=_synthetic_active_summary(artifact, hidden_dim),
            hidden_dim=hidden_dim,
            prior_dim=prior_dim,
        )
        written.append(feature_path)
    if not written:
        raise RecordSchemaError("labels", "at least one trainable Stage-A label", "empty")
    return {
        "feature_source": "synthetic-smoke",
        "feature_schema": STAGEA_STUDENT_FEATURE_SCHEMA,
        "features_written": len(written),
        "paths": [str(path) for path in written],
    }


def _scalar_priors(artifact: StageATeacherLabelArtifact, candidates: torch.Tensor, prior_dim: int) -> torch.Tensor:
    active_center = artifact.protected_active_positions.to(dtype=torch.float32).mean()
    seq_len = max(int(artifact.input_ids.numel()), 1)
    relative = (candidates.to(dtype=torch.float32) - active_center) / float(seq_len)
    regions = [item.region for item in artifact.candidate_positions]
    decoded = torch.tensor([1.0 if region == "decoded_prefix" else 0.0 for region in regions], dtype=torch.float32)
    masked = torch.tensor([1.0 if region == "masked_suffix" else 0.0 for region in regions], dtype=torch.float32)
    prompt = torch.tensor([1.0 if region == "prompt" else 0.0 for region in regions], dtype=torch.float32)
    progress = torch.full_like(relative, float(artifact.block_index + 1) / float(artifact.block_index + 2))
    priors = torch.stack((relative, relative.abs(), decoded, masked + prompt, progress), dim=-1)
    if prior_dim > priors.size(1):
        raise RecordSchemaError("prior_dim", f"<= {priors.size(1)}", str(prior_dim))
    return priors[:, :prior_dim]


def _synthetic_candidate_hidden(artifact: StageATeacherLabelArtifact, hidden_dim: int) -> torch.Tensor:
    layer_count = len(artifact.layer_indices)
    candidate_count = len(artifact.candidate_positions)
    hidden = torch.zeros((layer_count, candidate_count, hidden_dim), dtype=torch.float32)
    positions = torch.tensor(tuple(item.position for item in artifact.candidate_positions), dtype=torch.float32)
    seq_len = float(max(int(artifact.input_ids.numel()), 1))
    utility = torch.nan_to_num(artifact.utility_normalized.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if hidden_dim >= 1:
        hidden[:, :, 0] = positions.unsqueeze(0) / seq_len
    if hidden_dim >= 2:
        hidden[:, :, 1] = utility
    if hidden_dim >= 3:
        hidden[:, :, 2] = torch.arange(layer_count, dtype=torch.float32).unsqueeze(1) / float(max(layer_count, 1))
    if hidden_dim >= 4:
        hidden[:, :, 3] = 1.0
    return hidden


def _synthetic_active_summary(artifact: StageATeacherLabelArtifact, hidden_dim: int) -> torch.Tensor:
    layer_count = len(artifact.layer_indices)
    summary = torch.zeros((layer_count, hidden_dim), dtype=torch.float32)
    active = artifact.protected_active_positions.to(dtype=torch.float32)
    seq_len = float(max(int(artifact.input_ids.numel()), 1))
    if hidden_dim >= 1:
        summary[:, 0] = active.mean() / seq_len
    if hidden_dim >= 2:
        summary[:, 1] = float(artifact.block_index + 1) / float(artifact.block_index + 2)
    if hidden_dim >= 3:
        summary[:, 2] = torch.arange(layer_count, dtype=torch.float32) / float(max(layer_count, 1))
    if hidden_dim >= 4:
        summary[:, 3] = 1.0
    return summary


def _validate_feature_schema(payload: Mapping[str, ArtifactValue]) -> None:
    schema = payload.get(FEATURE_SCHEMA_KEY)
    if schema is not None and schema != STAGEA_STUDENT_FEATURE_SCHEMA:
        raise RecordSchemaError(FEATURE_SCHEMA_KEY, STAGEA_STUDENT_FEATURE_SCHEMA, str(schema))


def _required_tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = payload.get(key)
    if value is None:
        raise RecordSchemaError(key, "explicit current-state hidden tensor", "missing")
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _validate_training_artifact(artifact: StageATeacherLabelArtifact) -> None:
    if artifact.schema_version != STAGEA_SCHEMA_VERSION:
        raise RecordSchemaError("schema_version", str(STAGEA_SCHEMA_VERSION), str(artifact.schema_version))
    if artifact.teacher_name == "dense_trace":
        raise RecordSchemaError("teacher_name", "Stage-A v2 teacher label", artifact.teacher_name)
    if not bool(artifact.observed_mask.any()):
        raise RecordSchemaError("observed_mask", "at least one observed label", "all false")
    if bool(artifact.cost_metadata.get("requires_attention_at_inference", False)):
        raise RecordSchemaError("cost_metadata.requires_attention_at_inference", "false", "true")


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        paths = (path,) if path.suffix == ".pt" else ()
    elif path.exists():
        paths = tuple(sorted(path.rglob("*.pt")))
    else:
        raise RecordSchemaError("labels", "existing file or directory", str(path))
    if not paths:
        raise RecordSchemaError("labels", "at least one .pt file", str(path))
    return paths
