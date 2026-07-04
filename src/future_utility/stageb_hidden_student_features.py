from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import torch

from .records import ArtifactValue, JsonValue, RecordSchemaError, load_artifact_payload
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact, artifact_from_payload
from .stageb_refresh_payloads import StageBPayloadValue
from .stageb_refresh_teachers import assert_primary_student_trainable_finite

STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA: Final = "stageb_hidden_student_features_v1"
FEATURE_SCHEMA_KEY: Final = "student_feature_schema"
CANDIDATE_HIDDEN_KEY: Final = "candidate_hidden"
ACTIVE_SUMMARY_KEY: Final = "active_summary"
DEFAULT_PRIOR_DIM: Final = 5
HiddenFeatureSummaryValue: TypeAlias = int | str | list[str]


@dataclass(frozen=True, slots=True)
class StageBHiddenStudentFeatures:
    candidate_hidden: torch.Tensor
    active_summary: torch.Tensor
    scalar_priors: torch.Tensor
    layer_indices: torch.Tensor


@dataclass(frozen=True, slots=True)
class StageBHiddenStudentBatch:
    features: StageBHiddenStudentFeatures
    utility_raw: torch.Tensor
    observed_mask: torch.Tensor
    label_provenance: Mapping[str, JsonValue]


def build_stageb_hidden_student_features(
    artifact: StageBRefreshDecisionArtifact,
    *,
    prior_dim: int = DEFAULT_PRIOR_DIM,
) -> StageBHiddenStudentFeatures:
    assert_primary_student_trainable_finite(artifact)
    replay = artifact.finite_replay_payload
    if replay is None:
        raise RecordSchemaError("finite_replay_payload", "persisted current hidden states", "missing")
    candidates = tuple(candidate.position for candidate in artifact.candidate_positions)
    active = artifact.active_query_positions
    hidden = replay.current_cache.hidden_states.to(dtype=torch.float32)
    candidate_hidden = hidden[:, list(candidates), :]
    active_summary = hidden[:, list(active), :].mean(dim=1)
    scalar_priors = _scalar_priors(artifact, prior_dim).unsqueeze(0).repeat(len(artifact.layer_indices), 1, 1)
    features = StageBHiddenStudentFeatures(
        candidate_hidden=candidate_hidden,
        active_summary=active_summary,
        scalar_priors=scalar_priors,
        layer_indices=torch.tensor(artifact.layer_indices, dtype=torch.long),
    )
    validate_stageb_hidden_student_features(features, prior_dim=prior_dim)
    return features


def save_stageb_hidden_student_feature_artifact(
    artifact: StageBRefreshDecisionArtifact,
    path: str | Path,
    *,
    prior_dim: int = DEFAULT_PRIOR_DIM,
) -> None:
    features = build_stageb_hidden_student_features(artifact, prior_dim=prior_dim)
    payload = _compact_label_payload(artifact)
    payload.update(
        {
            FEATURE_SCHEMA_KEY: STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA,
            CANDIDATE_HIDDEN_KEY: features.candidate_hidden.detach().cpu(),
            ACTIVE_SUMMARY_KEY: features.active_summary.detach().cpu(),
            "hidden_dim": int(features.candidate_hidden.size(-1)),
            "prior_dim": prior_dim,
            "hidden_feature_source": "finite_current_hidden_states",
        }
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def write_stageb_hidden_student_features(
    labels: str | Path,
    out: str | Path,
    *,
    prior_dim: int = DEFAULT_PRIOR_DIM,
) -> dict[str, HiddenFeatureSummaryValue]:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.pt"):
        stale.unlink()
    written: list[Path] = []
    hidden_dims: set[int] = set()
    for label_path in _pt_paths(Path(labels)):
        artifact = artifact_from_payload(load_artifact_payload(label_path))
        features = build_stageb_hidden_student_features(artifact, prior_dim=prior_dim)
        feature_path = out_dir / f"{label_path.stem}-hidden-student-features.pt"
        save_stageb_hidden_student_feature_artifact(artifact, feature_path, prior_dim=prior_dim)
        hidden_dims.add(int(features.candidate_hidden.size(-1)))
        written.append(feature_path)
    if not written:
        raise RecordSchemaError("labels", "at least one finite Stage-B label", "empty")
    return {
        "stage": "B",
        "feature_schema": STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA,
        "feature_source": "finite_current_hidden_states",
        "features_written": len(written),
        "hidden_dims": [str(item) for item in sorted(hidden_dims)],
        "paths": [str(path) for path in written],
    }


def load_stageb_hidden_student_feature_batch(path: str | Path) -> StageBHiddenStudentBatch:
    payload = load_artifact_payload(path)
    _validate_feature_schema(payload)
    artifact = artifact_from_payload(payload)
    assert_primary_student_trainable_finite(artifact)
    candidate_hidden = _required_tensor(payload, CANDIDATE_HIDDEN_KEY)
    active_summary = _required_tensor(payload, ACTIVE_SUMMARY_KEY)
    prior_dim = _payload_int(payload, "prior_dim")
    scalar_priors = _scalar_priors(artifact, prior_dim).unsqueeze(0).repeat(len(artifact.layer_indices), 1, 1)
    features = StageBHiddenStudentFeatures(
        candidate_hidden=candidate_hidden,
        active_summary=active_summary,
        scalar_priors=scalar_priors,
        layer_indices=torch.tensor(artifact.layer_indices, dtype=torch.long),
    )
    validate_stageb_hidden_student_features(features, prior_dim=prior_dim)
    return StageBHiddenStudentBatch(
        features=features,
        utility_raw=artifact.utility_raw,
        observed_mask=artifact.observed_mask,
        label_provenance={
            "refresh_value_source": artifact.refresh_value_source,
            "sample_id": artifact.sample_id,
        },
    )


def load_stageb_hidden_student_feature_batches(root: str | Path) -> tuple[StageBHiddenStudentBatch, ...]:
    batches = tuple(load_stageb_hidden_student_feature_batch(path) for path in _pt_paths(Path(root)))
    if not batches:
        raise RecordSchemaError("hidden student features", "at least one .pt artifact", "empty")
    return batches


def validate_stageb_hidden_student_features(features: StageBHiddenStudentFeatures, *, prior_dim: int) -> None:
    hidden = features.candidate_hidden
    active = features.active_summary
    priors = features.scalar_priors
    layers = features.layer_indices
    if hidden.dim() != 3:
        raise RecordSchemaError("candidate_hidden", "rank 3 [layers, candidates, hidden]", tuple(hidden.shape))
    if active.shape != (hidden.size(0), hidden.size(2)):
        raise RecordSchemaError("active_summary", str((hidden.size(0), hidden.size(2))), tuple(active.shape))
    if priors.shape != (hidden.size(0), hidden.size(1), prior_dim):
        raise RecordSchemaError("scalar_priors", str((hidden.size(0), hidden.size(1), prior_dim)), tuple(priors.shape))
    if layers.shape != (hidden.size(0),):
        raise RecordSchemaError("layer_indices", str((hidden.size(0),)), tuple(layers.shape))
    for name, tensor in ((CANDIDATE_HIDDEN_KEY, hidden), (ACTIVE_SUMMARY_KEY, active), ("scalar_priors", priors)):
        if not torch.is_floating_point(tensor) or not bool(torch.isfinite(tensor).all()):
            raise RecordSchemaError(name, "finite floating tensor", str(tensor.dtype))


def _scalar_priors(artifact: StageBRefreshDecisionArtifact, prior_dim: int) -> torch.Tensor:
    if prior_dim < 0 or prior_dim > DEFAULT_PRIOR_DIM:
        raise RecordSchemaError("prior_dim", f"[0, {DEFAULT_PRIOR_DIM}]", str(prior_dim))
    active_center = sum(artifact.active_query_positions) / float(len(artifact.active_query_positions))
    seq_len = max(int(artifact.input_ids.numel()), 1)
    positions = torch.tensor(tuple(candidate.position for candidate in artifact.candidate_positions), dtype=torch.float32)
    relative = (positions - active_center) / float(seq_len)
    decoded = torch.tensor([1.0 if item.region == "decoded_prefix" else 0.0 for item in artifact.candidate_positions], dtype=torch.float32)
    masked = torch.tensor([1.0 if item.region == "masked_suffix" else 0.0 for item in artifact.candidate_positions], dtype=torch.float32)
    prompt = torch.tensor([1.0 if item.region == "prompt" else 0.0 for item in artifact.candidate_positions], dtype=torch.float32)
    progress = torch.full_like(relative, float(artifact.block_index + 1) / float(artifact.block_index + 2))
    return torch.stack((relative, relative.abs(), decoded, masked + prompt, progress), dim=-1)[:, :prior_dim]


def _compact_label_payload(artifact: StageBRefreshDecisionArtifact) -> dict[str, StageBPayloadValue]:
    return {key: value for key, value in artifact.to_payload().items() if not key.startswith("finite_")}


def _validate_feature_schema(payload: Mapping[str, ArtifactValue]) -> None:
    schema = payload.get(FEATURE_SCHEMA_KEY)
    if schema != STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA:
        raise RecordSchemaError(FEATURE_SCHEMA_KEY, STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA, str(schema))


def _required_tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = payload.get(key)
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value.to(dtype=torch.float32)


def _payload_int(payload: Mapping[str, ArtifactValue], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", str(value))
    return value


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
