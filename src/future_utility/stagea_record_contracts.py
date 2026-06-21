from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import torch

from .records import ArtifactValue, Metadata, RecordSchemaError

STAGEA_SCHEMA_VERSION: Final = 2

REGIONS_BY_SCOPE: Final[Mapping[str, frozenset[str]]] = {
    "response_nonactive": frozenset(("decoded_prefix", "masked_suffix")),
    "all_nonactive": frozenset(("prompt", "decoded_prefix", "masked_suffix")),
}
INTEGER_TENSOR_FIELDS: Final = ("input_ids", "protected_prompt_positions", "protected_active_positions")


@dataclass(frozen=True, slots=True)
class StageACandidatePosition:
    position: int
    region: str

    def __post_init__(self) -> None:
        _expect_nonnegative_int("candidate position", self.position)
        _expect_member("candidate region", self.region, REGIONS_BY_SCOPE["all_nonactive"])


@dataclass(frozen=True, slots=True)
class StageAHorizonEvent:
    position: int
    token_id: int
    event_step: int

    def __post_init__(self) -> None:
        _expect_nonnegative_int("horizon position", self.position)
        _expect_nonnegative_int("horizon token_id", self.token_id)
        _expect_nonnegative_int("horizon event_step", self.event_step)


@dataclass(frozen=True, slots=True)
class StageADecisionProtocol:
    decision_delay: int = 1
    decision_cadence: str = "once_per_block"
    mask_lifetime: str = "until_block_end"
    reentry: str = "next_block_refresh_only"

    def __post_init__(self) -> None:
        _expect_nonnegative_int("decision_delay", self.decision_delay)
        for name, actual, expected in (
            ("decision_delay", self.decision_delay, 1),
            ("decision_cadence", self.decision_cadence, "once_per_block"),
            ("mask_lifetime", self.mask_lifetime, "until_block_end"),
            ("reentry", self.reentry, "next_block_refresh_only"),
        ):
            if actual != expected:
                raise RecordSchemaError(name, str(expected), str(actual))


@dataclass(frozen=True, slots=True)
class StageATeacherLabelArtifact:
    sample_id: str
    dataset_name: str
    split: str
    model_name: str
    decoding_config_hash: str
    input_ids: torch.Tensor
    prompt_len: int
    block_index: int
    decision_step: int
    candidate_scope: str
    candidate_positions: tuple[StageACandidatePosition, ...]
    protected_prompt_positions: torch.Tensor
    protected_active_positions: torch.Tensor
    decision_protocol: StageADecisionProtocol
    horizon_events: tuple[StageAHorizonEvent, ...]
    layer_indices: tuple[int, ...]
    teacher_name: str
    utility_raw: torch.Tensor
    utility_normalized: torch.Tensor
    observed_mask: torch.Tensor
    valid_layer_flags: torch.Tensor
    raw_scale_summary: Metadata
    cost_metadata: Metadata
    coverage_metadata: Metadata
    utility_kl: torch.Tensor | None = None
    schema_version: int = STAGEA_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _expect_equal("schema_version", STAGEA_SCHEMA_VERSION, self.schema_version)
        for name in ("prompt_len", "block_index", "decision_step"):
            _expect_nonnegative_int(name, getattr(self, name))
        _expect_member("candidate_scope", self.candidate_scope, frozenset(REGIONS_BY_SCOPE))
        _expect_tensor_contract(self)
        _expect_shape_contract(self)
        _expect_metadata_fields(self)
        _expect_position_contract(self)

    def to_payload(self) -> dict[str, ArtifactValue]:
        payload = {
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "model_name": self.model_name,
            "decoding_config_hash": self.decoding_config_hash,
            "input_ids": self.input_ids.detach().cpu(),
            "prompt_len": self.prompt_len,
            "block_index": self.block_index,
            "decision_step": self.decision_step,
            "candidate_scope": self.candidate_scope,
            "candidate_positions": tuple((item.position, item.region) for item in self.candidate_positions),
            "protected_prompt_positions": self.protected_prompt_positions.detach().cpu(),
            "protected_active_positions": self.protected_active_positions.detach().cpu(),
            "decision_protocol": (
                self.decision_protocol.decision_delay,
                self.decision_protocol.decision_cadence,
                self.decision_protocol.mask_lifetime,
                self.decision_protocol.reentry,
            ),
            "horizon_events": tuple((item.position, item.token_id, item.event_step) for item in self.horizon_events),
            "layer_indices": self.layer_indices,
            "teacher_name": self.teacher_name,
            "utility_raw": self.utility_raw.detach().cpu(),
            "utility_normalized": self.utility_normalized.detach().cpu(),
            "observed_mask": self.observed_mask.detach().cpu(),
            "valid_layer_flags": self.valid_layer_flags.detach().cpu(),
            "raw_scale_summary": dict(self.raw_scale_summary),
            "cost_metadata": dict(self.cost_metadata),
            "coverage_metadata": dict(self.coverage_metadata),
        }
        if self.utility_kl is not None:
            payload["utility_kl"] = self.utility_kl.detach().cpu()
        return payload


def _expect_tensor_contract(artifact: StageATeacherLabelArtifact) -> None:
    for name, tensor, rank in (
        ("input_ids", artifact.input_ids, 1),
        ("protected_prompt_positions", artifact.protected_prompt_positions, 1),
        ("protected_active_positions", artifact.protected_active_positions, 1),
        ("utility_raw", artifact.utility_raw, 2),
        ("utility_normalized", artifact.utility_normalized, 2),
        ("observed_mask", artifact.observed_mask, 2),
        ("valid_layer_flags", artifact.valid_layer_flags, 1),
    ):
        _expect_rank(name, tensor, rank)
    for name, tensor in (
        ("observed_mask", artifact.observed_mask),
        ("valid_layer_flags", artifact.valid_layer_flags),
    ):
        if tensor.dtype != torch.bool:
            raise RecordSchemaError(name, "torch.bool", str(tensor.dtype))
    for name in INTEGER_TENSOR_FIELDS:
        tensor = getattr(artifact, name)
        if tensor.dtype == torch.bool or torch.is_floating_point(tensor) or torch.is_complex(tensor):
            raise RecordSchemaError(name, "integer tensor", str(tensor.dtype))
    for name, tensor in (
        ("utility_raw", artifact.utility_raw),
        ("utility_normalized", artifact.utility_normalized),
    ):
        if not torch.is_floating_point(tensor):
            raise RecordSchemaError(name, "floating tensor", str(tensor.dtype))
    if artifact.utility_kl is not None:
        _expect_rank("utility_kl", artifact.utility_kl, 2)
        if not torch.is_floating_point(artifact.utility_kl):
            raise RecordSchemaError("utility_kl", "floating tensor", str(artifact.utility_kl.dtype))


def _expect_shape_contract(artifact: StageATeacherLabelArtifact) -> None:
    if artifact.prompt_len > artifact.input_ids.numel():
        raise RecordSchemaError("prompt_len", f"<= {artifact.input_ids.numel()}", str(artifact.prompt_len))
    if not artifact.candidate_positions or not artifact.horizon_events or not artifact.layer_indices:
        raise RecordSchemaError("stagea arrays", "non-empty candidates/horizons/layers", "empty")
    _expect_equal("utility_normalized", tuple(artifact.utility_raw.shape), tuple(artifact.utility_normalized.shape))
    _expect_equal("observed_mask", tuple(artifact.utility_raw.shape), tuple(artifact.observed_mask.shape))
    if artifact.utility_kl is not None:
        _expect_equal("utility_kl", tuple(artifact.utility_raw.shape), tuple(artifact.utility_kl.shape))
        _expect_secondary_metric_mask("utility_kl", artifact.utility_kl, artifact.observed_mask)
    _expect_equal("utility_raw layers", len(artifact.layer_indices), artifact.utility_raw.size(0))
    _expect_equal("utility_raw candidates", len(artifact.candidate_positions), artifact.utility_raw.size(1))
    _expect_equal("valid_layer_flags", len(artifact.layer_indices), artifact.valid_layer_flags.numel())
    invalid_layer_indices = any(isinstance(item, bool) or item < 0 for item in artifact.layer_indices)
    if invalid_layer_indices or len(set(artifact.layer_indices)) != len(artifact.layer_indices):
        raise RecordSchemaError("layer_indices", "unique non-negative int tuple", str(artifact.layer_indices))


def _expect_metadata_fields(artifact: StageATeacherLabelArtifact) -> None:
    for name, metadata in (
        ("raw_scale_summary", artifact.raw_scale_summary),
        ("cost_metadata", artifact.cost_metadata),
        ("coverage_metadata", artifact.coverage_metadata),
    ):
        _expect_metadata(name, metadata)


def _expect_position_contract(artifact: StageATeacherLabelArtifact) -> None:
    for name, values in (
        ("protected_prompt_positions", artifact.protected_prompt_positions),
        ("protected_active_positions", artifact.protected_active_positions),
    ):
        if torch.any((values < 0) | (values >= artifact.input_ids.numel())):
            raise RecordSchemaError(name, f"values in [0, {artifact.input_ids.numel()})", tuple(values.shape))
    if set(artifact.protected_prompt_positions.tolist()) != set(range(artifact.prompt_len)):
        raise RecordSchemaError(
            "protected_prompt_positions",
            f"complete prompt positions [0, {artifact.prompt_len})",
            "incomplete",
        )
    _expect_candidate_contract(
        artifact.candidate_scope,
        artifact.candidate_positions,
        artifact.input_ids.numel(),
    )
    if any(event.position >= artifact.input_ids.numel() for event in artifact.horizon_events):
        raise RecordSchemaError("horizon_events", f"positions in [0, {artifact.input_ids.numel()})", "out-of-bounds")
    candidates = {candidate.position for candidate in artifact.candidate_positions}
    protected = set(artifact.protected_prompt_positions.tolist()) | set(artifact.protected_active_positions.tolist())
    if candidates.intersection(protected):
        raise RecordSchemaError("candidate_positions", "disjoint from protected prompt/active positions", "overlap")


def _expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))


def _expect_secondary_metric_mask(name: str, values: torch.Tensor, observed_mask: torch.Tensor) -> None:
    if not bool(torch.isfinite(values[observed_mask]).all()):
        raise RecordSchemaError(name, "finite observed entries", "non-finite")
    if bool(torch.isfinite(values[~observed_mask]).any()):
        raise RecordSchemaError(name, "non-finite unobserved entries", "finite")


def _expect_member(name: str, value: str, allowed: frozenset[str]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise RecordSchemaError(name, "|".join(sorted(allowed)), str(value))


def _expect_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecordSchemaError(name, "non-negative int", str(value))


def _expect_equal(name: str, expected: int | tuple[int, ...], actual: int | tuple[int, ...]) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), str(actual))


def _expect_metadata(name: str, metadata: Metadata) -> None:
    if not all(isinstance(key, str) and isinstance(value, (bool, float, int, str)) for key, value in metadata.items()):
        raise RecordSchemaError(name, "JSON-scalar metadata mapping", "non-json")


def _expect_candidate_contract(
    candidate_scope: str,
    candidate_positions: tuple[StageACandidatePosition, ...],
    upper_bound: int,
) -> None:
    allowed_regions = REGIONS_BY_SCOPE[candidate_scope]
    seen: set[int] = set()
    for candidate in candidate_positions:
        if candidate.position >= upper_bound:
            raise RecordSchemaError("candidate_positions", f"{candidate_scope} positions/regions", str(candidate))
        if candidate.position in seen or candidate.region not in allowed_regions:
            raise RecordSchemaError("candidate_positions", f"{candidate_scope} positions/regions", str(candidate))
        seen.add(candidate.position)
