from __future__ import annotations

from dataclasses import dataclass

import torch

from .records import RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_eval_metrics import metric_dict
from .stageb_refresh_eval_types import EvalJsonValue, StageBRefreshEvalInputs


def e5_harmful_refresh(
    finite_labels: tuple[StageBRefreshDecisionArtifact, ...],
    inputs: StageBRefreshEvalInputs,
) -> dict[str, EvalJsonValue]:
    observations = negative_observations(finite_labels)
    negative_values = torch.tensor([item.value for item in observations], dtype=torch.float32)
    all_values = observed_values(finite_labels)
    scheduler_metrics = metric_dict(inputs.scheduler_payload.get("policy_metrics", {}))
    return {
        "negative_refresh_count": len(observations),
        "negative_refresh_frequency": len(observations) / int(all_values.numel()),
        "negative_refresh_distribution": distribution(negative_values),
        "signed_values_collapsed_to_abs_risk": False,
        "slices_by_layer": slice_counts(observations, "layer"),
        "slices_by_age": slice_counts(observations, "age"),
        "slices_by_token_type": slice_counts(observations, "token_type"),
        "slices_by_denoising_phase": slice_counts(observations, "denoising_phase"),
        "magnitude_only_separates_negative_values": magnitude_separates_negatives(all_values),
        "preserving_negative_refresh_quality_delta_nll": -float(negative_values.abs().sum().item()),
        "preserving_negative_refresh_speed_impact": float(scheduler_metrics.get("negative_reuse_count", 0.0)),
        "quality_speed_impact_of_preserving_negative_refresh_tokens": {
            "reused_negative_count": float(scheduler_metrics.get("negative_reuse_count", 0.0)),
            "candidate_refresh_total": float(scheduler_metrics.get("candidate_refresh_total", 0.0)),
        },
    }


def observed_values(labels: tuple[StageBRefreshDecisionArtifact, ...]) -> torch.Tensor:
    if not labels:
        raise RecordSchemaError("finite labels", "at least one signed finite teacher label", "empty")
    values = tuple(label.utility_raw[label.observed_mask].to(dtype=torch.float32) for label in labels)
    observed = torch.cat(values)
    if observed.numel() == 0:
        raise RecordSchemaError("finite labels", "observed signed values", "empty")
    return observed


@dataclass(frozen=True, slots=True)
class NegativeObservation:
    value: float
    layer: str
    age: str
    token_type: str
    denoising_phase: str


def negative_observations(labels: tuple[StageBRefreshDecisionArtifact, ...]) -> tuple[NegativeObservation, ...]:
    observations: list[NegativeObservation] = []
    for label in labels:
        for layer_index, layer in enumerate(label.layer_indices):
            for candidate_index, candidate in enumerate(label.candidate_positions):
                if bool(label.observed_mask[layer_index, candidate_index]):
                    value = float(label.utility_raw[layer_index, candidate_index].item())
                    if value < 0.0:
                        age = int(label.mixed_cache_state.cache_age[layer_index, candidate_index].item())
                        observations.append(
                            NegativeObservation(
                                value=value,
                                layer=str(layer),
                                age=age_bucket(age),
                                token_type=candidate.region,
                                denoising_phase=denoising_phase(label, candidate.position),
                            )
                        )
    if not observations:
        raise RecordSchemaError("E5_harmful_refresh", "at least one T < 0 observation", "none")
    return tuple(observations)


def distribution(values: torch.Tensor) -> dict[str, EvalJsonValue]:
    return {
        "min": float(values.min().item()),
        "mean": float(values.mean().item()),
        "max": float(values.max().item()),
        "count": int(values.numel()),
    }


def slice_counts(observations: tuple[NegativeObservation, ...], field: str) -> dict[str, EvalJsonValue]:
    counts: dict[str, EvalJsonValue] = {}
    for item in observations:
        key = getattr(item, field)
        previous = counts.get(key, 0)
        counts[key] = int(previous) + 1
    return counts


def magnitude_separates_negatives(values: torch.Tensor) -> bool:
    negative_abs = values[values < 0.0].abs()
    nonnegative_abs = values[values >= 0.0].abs()
    if negative_abs.numel() == 0 or nonnegative_abs.numel() == 0:
        return False
    return float(negative_abs.mean().item()) > float(nonnegative_abs.mean().item())


def age_bucket(age: int) -> str:
    if age <= 1:
        return "0-1"
    if age <= 4:
        return "2-4"
    return "5+"


def denoising_phase(label: StageBRefreshDecisionArtifact, position: int) -> str:
    if position < label.prompt_len:
        return "prompt"
    if position < min(label.active_query_positions):
        return "decoded_prefix"
    return "masked_suffix"
