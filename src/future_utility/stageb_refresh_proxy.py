from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, TypeAlias, assert_never

import torch

from .records import JsonValue, RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_policy_state import lagged_attention_score
from .stageb_refresh_records import load_stageb_refresh_artifact, save_stageb_refresh_artifact

ONLINE_PROXY_NAME: Final = "online_refresh_proxy"
PROXY_SCHEMA_VERSION: Final = 1

ProxySummaryValue: TypeAlias = bool | float | int | str | list[str]


class ProxyFeatureKind(str, Enum):
    ONLINE_PRODUCT = "online_product"
    OFFLINE_TRUE_DRIFT = "offline_true_drift"
    OFFLINE_TRUE_SENSITIVITY = "offline_true_sensitivity"
    MECHANISTIC_V_SIDE = "mechanistic_v_side"
    MECHANISTIC_K_SIDE = "mechanistic_k_side"
    SAME_STEP_FULL_ATTENTION = "same_step_full_attention"


@dataclass(frozen=True, slots=True)
class StageBOnlineRefreshProxy:
    changed_context_exposure: torch.Tensor
    lagged_reader_sensitivity: torch.Tensor
    online_product: torch.Tensor
    deployability: str


@dataclass(frozen=True, slots=True)
class StageBOfflineMeasuredProxy:
    true_drift: torch.Tensor
    true_sensitivity: torch.Tensor
    drift_sensitivity_product: torch.Tensor
    mechanistic_v_side: torch.Tensor
    mechanistic_k_side: torch.Tensor
    deployability: str


def build_online_refresh_proxy(trace: StageBRefreshDecisionArtifact) -> StageBOnlineRefreshProxy:
    exposure = _changed_context_exposure(trace)
    sensitivity = _lagged_reader_sensitivity(trace)
    return StageBOnlineRefreshProxy(
        changed_context_exposure=exposure,
        lagged_reader_sensitivity=sensitivity,
        online_product=exposure * sensitivity,
        deployability="online_deployable",
    )


def _online_feature_means(online: StageBOnlineRefreshProxy) -> dict[str, JsonValue]:
    return {
        "online_changed_context_exposure_mean": float(online.changed_context_exposure.mean().item()),
        "online_lagged_reader_sensitivity_mean": float(online.lagged_reader_sensitivity.mean().item()),
        "online_product_mean": float(online.online_product.mean().item()),
    }


def online_proxy_feature_metadata(trace: StageBRefreshDecisionArtifact) -> dict[str, JsonValue]:
    """The three online_* feature means the Stage-B student reads, computed from a trace artifact.

    Injected into the base trace proxy_metadata so finite/gradient/proxy labels all carry the
    real drift/sensitivity signal instead of the student silently falling back (see
    stageb_refresh_student._candidate_features).
    """
    return _online_feature_means(build_online_refresh_proxy(trace))


def build_offline_measured_proxy(
    trace: StageBRefreshDecisionArtifact,
    *,
    fresh_cache_summary: torch.Tensor | None,
    stale_cache_summary: torch.Tensor | None,
    same_step_full_attention: torch.Tensor | None = None,
) -> StageBOfflineMeasuredProxy:
    if fresh_cache_summary is None:
        raise RecordSchemaError("fresh_cache_summary", "tensor for offline measured proxy", "missing")
    if stale_cache_summary is None:
        raise RecordSchemaError("stale_cache_summary", "tensor for offline measured proxy", "missing")
    expected = tuple(trace.utility_raw.shape)
    fresh = _layer_candidate_summary("fresh_cache_summary", fresh_cache_summary, expected)
    stale = _layer_candidate_summary("stale_cache_summary", stale_cache_summary, expected)
    drift = torch.abs(fresh - stale)
    sensitivity = _offline_sensitivity(trace, same_step_full_attention, expected)
    return StageBOfflineMeasuredProxy(
        true_drift=drift,
        true_sensitivity=sensitivity,
        drift_sensitivity_product=drift * sensitivity,
        mechanistic_v_side=drift,
        mechanistic_k_side=drift * torch.sqrt(torch.clamp(sensitivity, min=0.0)),
        deployability="offline_measured",
    )


def assert_deployable_scheduler_proxy(feature: ProxyFeatureKind) -> None:
    match feature:
        case ProxyFeatureKind.ONLINE_PRODUCT:
            return
        case (
            ProxyFeatureKind.OFFLINE_TRUE_DRIFT
            | ProxyFeatureKind.OFFLINE_TRUE_SENSITIVITY
            | ProxyFeatureKind.MECHANISTIC_V_SIDE
            | ProxyFeatureKind.MECHANISTIC_K_SIDE
            | ProxyFeatureKind.SAME_STEP_FULL_ATTENTION
        ):
            raise RecordSchemaError(
                "deployment scheduler proxy",
                "online_deployable",
                feature.value,
            )
        case unreachable:
            assert_never(unreachable)


def build_proxy_artifact(trace: StageBRefreshDecisionArtifact) -> StageBRefreshDecisionArtifact:
    online = build_online_refresh_proxy(trace)
    utility_raw = online.online_product.to(dtype=torch.float32)
    return StageBRefreshDecisionArtifact(
        sample_id=trace.sample_id,
        dataset_name=trace.dataset_name,
        split=trace.split,
        model_name=trace.model_name,
        decoding_config_hash=trace.decoding_config_hash,
        input_ids=trace.input_ids,
        prompt_len=trace.prompt_len,
        block_index=trace.block_index,
        decision_step=trace.decision_step,
        candidate_scope=trace.candidate_scope,
        candidate_positions=trace.candidate_positions,
        active_query_positions=trace.active_query_positions,
        base_refresh_set=trace.base_refresh_set,
        dense_pseudo_targets=trace.dense_pseudo_targets,
        mixed_cache_state=trace.mixed_cache_state,
        layer_indices=trace.layer_indices,
        refresh_value_source=ONLINE_PROXY_NAME,
        utility_raw=utility_raw,
        utility_normalized=_normalize_nonnegative(utility_raw),
        observed_mask=torch.ones_like(trace.observed_mask, dtype=torch.bool),
        raw_metadata=_raw_metadata(trace),
        cost_metadata=_cost_metadata(trace),
        proxy_metadata=_proxy_metadata(trace, online),
        scheduler_metadata=_scheduler_metadata(trace),
        coverage_metadata={"observed_fraction": 1.0},
    )


def write_proxy_refresh_labels(trace: str | Path, out: str | Path) -> dict[str, ProxySummaryValue]:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_label in out_dir.glob("*.pt"):
        stale_label.unlink()
    written: list[Path] = []
    online_means: list[torch.Tensor] = []
    for record_path in _pt_paths(Path(trace)):
        record = load_stageb_refresh_artifact(record_path)
        artifact = build_proxy_artifact(record)
        label_path = out_dir / f"{record_path.stem}-{ONLINE_PROXY_NAME}.pt"
        save_stageb_refresh_artifact(artifact, label_path)
        written.append(label_path)
        online_means.append(artifact.utility_raw.mean().reshape(1))
    if not written:
        raise RecordSchemaError("trace", "at least one Stage-B trace record", "empty")
    online_scores = torch.cat(online_means)
    return {
        "stage": "B",
        "signal": ONLINE_PROXY_NAME,
        "labels_written": len(written),
        "paths": [str(path) for path in written],
        "online_deployable": True,
        "offline_measured_deployable": False,
        "same_step_full_attention_deployable": False,
        "online_product_mean": float(online_scores.mean().item()),
    }


def _changed_context_exposure(trace: StageBRefreshDecisionArtifact) -> torch.Tensor:
    ages = trace.mixed_cache_state.cache_age.to(dtype=torch.float32)
    refreshed_now = trace.mixed_cache_state.last_refresh_step == trace.decision_step
    return torch.where(refreshed_now, torch.zeros_like(ages), ages / (ages + 1.0))


def _lagged_reader_sensitivity(trace: StageBRefreshDecisionArtifact) -> torch.Tensor:
    scores = torch.tensor(
        [lagged_attention_score(candidate.position) for candidate in trace.candidate_positions],
        dtype=torch.float32,
    )
    layer_scale = torch.arange(1, len(trace.layer_indices) + 1, dtype=torch.float32).unsqueeze(1)
    return layer_scale * scores.unsqueeze(0)


def _offline_sensitivity(
    trace: StageBRefreshDecisionArtifact,
    same_step_full_attention: torch.Tensor | None,
    expected: tuple[int, int],
) -> torch.Tensor:
    if same_step_full_attention is None:
        return _lagged_reader_sensitivity(trace)
    return _layer_candidate_summary("same_step_full_attention", same_step_full_attention, expected)


def _layer_candidate_summary(
    name: str,
    tensor: torch.Tensor,
    expected: tuple[int, int],
) -> torch.Tensor:
    if not torch.is_floating_point(tensor):
        raise RecordSchemaError(name, "floating tensor", str(tensor.dtype))
    match tensor.dim():
        case 2:
            summary = tensor
        case 3:
            summary = tensor.mean(dim=-1)
        case _:
            raise RecordSchemaError(name, "rank 2 or rank 3", tuple(tensor.shape))
    if tuple(summary.shape) != expected:
        raise RecordSchemaError(name, str(expected), tuple(summary.shape))
    return summary.to(dtype=torch.float32)


def _normalize_nonnegative(values: torch.Tensor) -> torch.Tensor:
    maximum = values.max()
    if float(maximum.item()) <= 0.0:
        return torch.zeros_like(values)
    return values / maximum


def _raw_metadata(trace: StageBRefreshDecisionArtifact) -> dict[str, JsonValue]:
    metadata = dict(trace.raw_metadata)
    metadata.update(
        {
            "proxy_schema_version": PROXY_SCHEMA_VERSION,
            "primary_value_semantics": "online_deployable_proxy_score",
            "proxy_signal_family": "drift_sensitivity",
            "teacher_target_source": "dense_pseudo_targets",
        }
    )
    return metadata


def _cost_metadata(trace: StageBRefreshDecisionArtifact) -> dict[str, JsonValue]:
    metadata = dict(trace.cost_metadata)
    metadata.update(
        {
            "deployment_feature_cost": "cheap_current_state",
            "uses_same_step_full_attention_in_deployment": False,
            "uses_fresh_cache_tensors_in_deployment": False,
            "uses_cache_tensor_diff_in_deployment": False,
        }
    )
    return metadata


def _proxy_metadata(
    trace: StageBRefreshDecisionArtifact,
    online: StageBOnlineRefreshProxy,
) -> dict[str, JsonValue]:
    metadata = dict(trace.proxy_metadata)
    metadata.update(_online_feature_means(online))
    metadata.update(
        {
            "online_deployability": online.deployability,
            "online_deployable": True,
            "online_feature_set": "changed_context_exposure+lagged_reader_sensitivity",
            "offline_measured_deployability": "offline_measured",
            "offline_measured_available": False,
            "offline_measured_deployable": False,
            "offline_mechanistic_deployability": "offline_mechanistic",
            "offline_mechanistic_available": False,
            "offline_mechanistic_deployable": False,
            "same_step_full_attention_deployability": "diagnostic_only",
            "same_step_full_attention_deployable": False,
            "deployment_feature": ProxyFeatureKind.ONLINE_PRODUCT.value,
        }
    )
    return metadata


def _scheduler_metadata(trace: StageBRefreshDecisionArtifact) -> dict[str, JsonValue]:
    metadata = dict(trace.scheduler_metadata)
    metadata.update(
        {
            "deployment_proxy_feature": ProxyFeatureKind.ONLINE_PRODUCT.value,
            "deployment_proxy_rejects_same_step_full_attention": True,
            "proxy_self_reset_after_refresh": True,
        }
    )
    return metadata


def _pt_paths(trace: Path) -> Sequence[Path]:
    if trace.is_dir():
        return tuple(sorted(trace.glob("*.pt")))
    return (trace,)
