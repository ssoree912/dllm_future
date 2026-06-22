from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .records import Metadata, RecordSchemaError
from .stageb_gradient_tensors import (
    StageBCacheTensorBundle,
    StageBGradientTeacherCapture,
    clear_parameter_grads,
    expect_compatible_bundle,
    finite_float,
    first_order_residual,
    required_bundle,
    signed_gradient_dot,
    subtract_bundles,
    synthetic_capture,
)
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_records import (
    load_stageb_refresh_artifact,
    save_stageb_refresh_artifact,
)

SIGNED_GRADIENT_SOURCE = "signed_gradient_cache_delta"
NORM_PRODUCT_SOURCE = "gradient_norm_product"


@dataclass(frozen=True, slots=True)
class StageBGradientTeacherResult:
    artifact: StageBRefreshDecisionArtifact
    cache_delta: StageBCacheTensorBundle
    signed_dot_product: torch.Tensor
    raw_gradient_norm: torch.Tensor
    cache_delta_norm: torch.Tensor
    cosine_alignment: torch.Tensor
    first_order_residual: torch.Tensor | None


def build_gradient_cache_delta_label(
    artifact: StageBRefreshDecisionArtifact,
    capture: StageBGradientTeacherCapture,
    *,
    model: torch.nn.Module | None = None,
) -> StageBGradientTeacherResult:
    clear_parameter_grads(model)
    try:
        cached = required_bundle("cached_cache", capture.cached_cache)
        fresh = required_bundle("fresh_cache", capture.fresh_cache)
        gradients = required_bundle("cache_gradients", capture.cache_gradients)
        expect_compatible_bundle("fresh_cache", fresh, cached)
        expect_compatible_bundle("cache_gradients", gradients, cached)
        cache_delta = subtract_bundles(fresh, cached)
        signed, grad_norm, delta_norm, cosine = signed_gradient_dot(artifact, gradients, cache_delta)
        residual = first_order_residual(capture.finite_teacher_utility, signed)
        label = _label_from_artifact(
            artifact,
            signed=signed,
            grad_norm=grad_norm,
            delta_norm=delta_norm,
            cosine=cosine,
            residual=residual,
            gradient_source=capture.gradient_source,
        )
        validate_signed_gradient_label(label)
        return StageBGradientTeacherResult(
            artifact=label,
            cache_delta=cache_delta,
            signed_dot_product=signed,
            raw_gradient_norm=grad_norm,
            cache_delta_norm=delta_norm,
            cosine_alignment=cosine,
            first_order_residual=residual,
        )
    finally:
        clear_parameter_grads(model)


def validate_signed_gradient_label(artifact: StageBRefreshDecisionArtifact) -> None:
    norm_primary = artifact.cost_metadata.get("norm_product_primary", False)
    primary_signal = artifact.cost_metadata.get("primary_signal", "")
    if artifact.refresh_value_source == NORM_PRODUCT_SOURCE or norm_primary is True:
        raise RecordSchemaError("norm_product_primary", "False for primary teacher", True)
    if artifact.refresh_value_source != SIGNED_GRADIENT_SOURCE:
        raise RecordSchemaError("refresh_value_source", SIGNED_GRADIENT_SOURCE, artifact.refresh_value_source)
    if primary_signal != SIGNED_GRADIENT_SOURCE:
        raise RecordSchemaError("primary_signal", SIGNED_GRADIENT_SOURCE, str(primary_signal))


def label_gradient_trace(trace_dir: Path, out_dir: Path) -> tuple[StageBRefreshDecisionArtifact, ...]:
    paths = tuple(sorted(trace_dir.glob("*.pt")))
    if not paths:
        raise RecordSchemaError("trace", "at least one *.pt artifact", str(trace_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.pt"):
        stale.unlink()
    labels: list[StageBRefreshDecisionArtifact] = []
    for path in paths:
        artifact = load_stageb_refresh_artifact(path)
        result = build_gradient_cache_delta_label(artifact, synthetic_capture(artifact))
        save_stageb_refresh_artifact(result.artifact, out_dir / path.name)
        labels.append(result.artifact)
    return tuple(labels)


def gradient_label_summary(labels: Sequence[StageBRefreshDecisionArtifact]) -> dict[str, bool | float | int | str]:
    if not labels:
        raise RecordSchemaError("gradient labels", "non-empty labels", "empty")
    signed = torch.cat(tuple(label.utility_raw.reshape(-1) for label in labels))
    norm_product_primary = any(bool(label.cost_metadata.get("norm_product_primary", True)) for label in labels)
    parameter_grads = any(bool(label.cost_metadata.get("parameter_grads_accumulated", True)) for label in labels)
    return {
        "stage": "B",
        "label_count": len(labels),
        "signed_min": finite_float("signed_min", signed.min()),
        "signed_max": finite_float("signed_max", signed.max()),
        "norm_product_primary": norm_product_primary,
        "parameter_grads_accumulated": parameter_grads,
    }


def _label_from_artifact(
    artifact: StageBRefreshDecisionArtifact,
    *,
    signed: torch.Tensor,
    grad_norm: torch.Tensor,
    delta_norm: torch.Tensor,
    cosine: torch.Tensor,
    residual: torch.Tensor | None,
    gradient_source: str,
) -> StageBRefreshDecisionArtifact:
    return StageBRefreshDecisionArtifact(
        sample_id=artifact.sample_id,
        dataset_name=artifact.dataset_name,
        split=artifact.split,
        model_name=artifact.model_name,
        decoding_config_hash=artifact.decoding_config_hash,
        input_ids=artifact.input_ids,
        prompt_len=artifact.prompt_len,
        block_index=artifact.block_index,
        decision_step=artifact.decision_step,
        candidate_scope=artifact.candidate_scope,
        candidate_positions=artifact.candidate_positions,
        active_query_positions=artifact.active_query_positions,
        base_refresh_set=artifact.base_refresh_set,
        dense_pseudo_targets=artifact.dense_pseudo_targets,
        mixed_cache_state=artifact.mixed_cache_state,
        layer_indices=artifact.layer_indices,
        refresh_value_source=SIGNED_GRADIENT_SOURCE,
        utility_raw=signed.detach().cpu(),
        utility_normalized=(signed - signed.mean(dim=1, keepdim=True)).detach().cpu(),
        observed_mask=artifact.observed_mask.detach().cpu(),
        raw_metadata=_raw_metadata(signed, gradient_source, grad_norm, delta_norm, cosine, residual),
        cost_metadata=_cost_metadata(gradient_source, grad_norm, delta_norm),
        proxy_metadata=artifact.proxy_metadata,
        scheduler_metadata=artifact.scheduler_metadata,
        coverage_metadata=artifact.coverage_metadata,
    )


def _raw_metadata(
    signed: torch.Tensor,
    gradient_source: str,
    grad_norm: torch.Tensor,
    delta_norm: torch.Tensor,
    cosine: torch.Tensor,
    residual: torch.Tensor | None,
) -> Metadata:
    metadata: Metadata = {
        "teacher": SIGNED_GRADIENT_SOURCE,
        "cache_delta": "fresh-cache",
        "gradient_source": gradient_source,
        "signed_dot_product_min": finite_float("signed_dot_product_min", signed.min()),
        "signed_dot_product_max": finite_float("signed_dot_product_max", signed.max()),
        "raw_gradient_norm_mean": finite_float("raw_gradient_norm_mean", grad_norm.mean()),
        "cache_delta_norm_mean": finite_float("cache_delta_norm_mean", delta_norm.mean()),
        "cosine_alignment_mean": finite_float("cosine_alignment_mean", cosine.mean()),
        "finite_teacher_observed": residual is not None,
    }
    if residual is not None:
        metadata["first_order_residual_mean"] = finite_float("first_order_residual_mean", residual.mean())
    return metadata


def _cost_metadata(gradient_source: str, grad_norm: torch.Tensor, delta_norm: torch.Tensor) -> Metadata:
    return {
        "primary_signal": SIGNED_GRADIENT_SOURCE,
        "gradient_source": gradient_source,
        "capture_mode": "cache_tensors_and_intermediate_states",
        "cache_delta": "fresh-cache",
        "raw_gradient_norm_max": finite_float("raw_gradient_norm_max", grad_norm.max()),
        "cache_delta_norm_max": finite_float("cache_delta_norm_max", delta_norm.max()),
        "norm_product_primary": False,
        "parameter_grads_accumulated": False,
    }
