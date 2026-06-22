from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import torch
import torch.nn.functional as F

from .records import RecordSchemaError
from .stageb_partial_refresh import StageBLayerPathCache, StageBLayerPathReplay, StageBPartialRefreshExecutor, StageBPartialRefreshRequest
from .stageb_refresh_contracts import StageBFiniteReplayPayload, StageBRefreshDecisionArtifact
from .stageb_refresh_records import load_stageb_refresh_artifact

FINITE_TEACHER_NAME: Final = "finite_delta_nll_singleton"
FINITE_POLICY_SINGLETON_SPARSE: Final = "singleton_sparse"


@dataclass(frozen=True, slots=True)
class StageBFiniteTeacherRequest:
    trace_record: StageBRefreshDecisionArtifact
    executor: StageBPartialRefreshExecutor
    current_cache: StageBLayerPathCache
    observed_mask: torch.Tensor | None
    max_greedy_group_size: int = 2


@dataclass(frozen=True, slots=True)
class StageBFiniteTeacherLabels:
    artifact: StageBRefreshDecisionArtifact
    kl_secondary: torch.Tensor


def build_finite_singleton_refresh_labels(
    request: StageBFiniteTeacherRequest,
) -> StageBFiniteTeacherLabels:
    observed_mask = _observed_mask(request)
    target_ids = _target_ids(request.trace_record)
    target_positions = tuple(target.position for target in request.trace_record.dense_pseudo_targets)
    candidate_positions = tuple(candidate.position for candidate in request.trace_record.candidate_positions)
    utility_raw = torch.zeros(observed_mask.shape, dtype=torch.float32)
    kl_secondary = torch.full_like(utility_raw, float("nan"))
    replay_count = 0
    for layer_idx in range(observed_mask.size(0)):
        for candidate_idx, candidate_position in enumerate(candidate_positions):
            if bool(observed_mask[layer_idx, candidate_idx]):
                base_logits = _query_logits(_replay(request, candidate_positions, None), target_positions)
                singleton_logits = _query_logits(_replay(request, candidate_positions, candidate_position), target_positions)
                utility_raw[layer_idx, candidate_idx] = _signed_delta_nll(base_logits, singleton_logits, target_ids)
                kl_secondary[layer_idx, candidate_idx] = _kl_secondary(base_logits, singleton_logits)
                replay_count += 2
    artifact = _label_artifact(request, utility_raw, kl_secondary, observed_mask, replay_count)
    assert_primary_student_trainable_finite(artifact)
    return StageBFiniteTeacherLabels(artifact=artifact, kl_secondary=kl_secondary)


def assert_primary_student_trainable_finite(artifact: StageBRefreshDecisionArtifact) -> None:
    policy = str(artifact.cost_metadata.get("finite_policy", "missing"))
    semantics = str(artifact.raw_metadata.get("primary_value_semantics", "missing"))
    signed = bool(artifact.raw_metadata.get("signed", False))
    has_observed_mask = artifact.observed_mask.dtype == torch.bool and artifact.observed_mask.shape == artifact.utility_raw.shape
    if (
        artifact.refresh_value_source != FINITE_TEACHER_NAME
        or policy != FINITE_POLICY_SINGLETON_SPARSE
        or semantics != "signed_delta_nll"
        or not signed
        or not has_observed_mask
    ):
        raise RecordSchemaError(
            "finite primary labels",
            "signed_delta_nll singleton_sparse observed_mask",
            f"{artifact.refresh_value_source}:{policy}:{semantics}",
        )


def write_finite_refresh_labels(trace: str | Path, out: str | Path) -> dict[str, bool | float | int | str | list[str]]:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_label in out_dir.glob("*.pt"):
        stale_label.unlink()
    written: list[Path] = []
    signed_values: list[torch.Tensor] = []
    observed_count = 0
    total_count = 0
    for record_path in _pt_paths(Path(trace)):
        record = load_stageb_refresh_artifact(record_path)
        labels = build_finite_singleton_refresh_labels(_trace_replay_request(record))
        label_path = out_dir / f"{record_path.stem}-{FINITE_TEACHER_NAME}.pt"
        _save_finite_label(labels, label_path)
        written.append(label_path)
        observed = labels.artifact.observed_mask
        signed_values.append(labels.artifact.utility_raw[observed])
        observed_count += int(observed.sum().item())
        total_count += int(observed.numel())
    if not written:
        raise RecordSchemaError("trace", "at least one Stage-B trace record", "empty")
    signed = torch.cat(signed_values)
    return {"stage": "B", "signal": FINITE_TEACHER_NAME, "labels_written": len(written), "paths": [str(path) for path in written], "signed_min": float(signed.min().item()), "signed_max": float(signed.max().item()), "observed_fraction": observed_count / total_count, "kl_secondary_present": True}


def _replay(
    request: StageBFiniteTeacherRequest,
    candidate_positions: tuple[int, ...],
    singleton_candidate_position: int | None,
) -> torch.Tensor:
    replay = request.executor.replay(StageBPartialRefreshRequest(input_ids=request.trace_record.input_ids, current_cache=request.current_cache, active_query_positions=request.trace_record.active_query_positions, candidate_positions=candidate_positions, base_refresh_positions=request.trace_record.base_refresh_set, singleton_candidate_position=singleton_candidate_position))
    return replay.logits


def _query_logits(logits: torch.Tensor, target_positions: tuple[int, ...]) -> torch.Tensor:
    return logits[list(target_positions)]


def _signed_delta_nll(base_logits: torch.Tensor, singleton_logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    target_ids = target_ids.to(base_logits.device)
    base_loss = F.cross_entropy(base_logits, target_ids, reduction="sum")
    singleton_loss = F.cross_entropy(singleton_logits, target_ids.to(singleton_logits.device), reduction="sum")
    return base_loss - singleton_loss.to(base_loss.device)


def _kl_secondary(base_logits: torch.Tensor, singleton_logits: torch.Tensor) -> torch.Tensor:
    return F.kl_div(F.log_softmax(singleton_logits, dim=-1), F.softmax(base_logits.to(singleton_logits.device), dim=-1), reduction="none").sum()


def _label_artifact(
    request: StageBFiniteTeacherRequest,
    utility_raw: torch.Tensor,
    kl_secondary: torch.Tensor,
    observed_mask: torch.Tensor,
    replay_count: int,
) -> StageBRefreshDecisionArtifact:
    trace = request.trace_record
    return replace(trace, refresh_value_source=FINITE_TEACHER_NAME, utility_raw=utility_raw, utility_normalized=_signed_normalize(utility_raw, observed_mask), observed_mask=observed_mask, raw_metadata=_raw_metadata(trace), cost_metadata=_cost_metadata(trace, observed_mask, kl_secondary, replay_count), proxy_metadata=trace.proxy_metadata, scheduler_metadata=_scheduler_metadata(trace, utility_raw, observed_mask, request.max_greedy_group_size), coverage_metadata=_coverage_metadata(observed_mask))


def _raw_metadata(trace: StageBRefreshDecisionArtifact) -> dict[str, bool | float | int | str]:
    return {**dict(trace.raw_metadata), "teacher_name": FINITE_TEACHER_NAME, "teacher_target_source": "dense_pseudo_targets", "replay_state_source": "finite_replay_payload", "primary_value_semantics": "signed_delta_nll", "signed": True, "uses_token_level_teacher_sums_as_subset_proof": False}


def _cost_metadata(
    trace: StageBRefreshDecisionArtifact,
    observed_mask: torch.Tensor,
    kl_secondary: torch.Tensor,
    replay_count: int,
) -> dict[str, bool | float | int | str]:
    observed_kl = kl_secondary[observed_mask]
    return {**dict(trace.cost_metadata), "teacher_name": FINITE_TEACHER_NAME, "finite_policy": FINITE_POLICY_SINGLETON_SPARSE, "primary_metric": "signed_delta_nll", "secondary_metric": "kl_singleton_to_base", "kl_secondary_present": True, "kl_secondary_mean": float(observed_kl.mean().item()), "num_replays": replay_count, "uses_token_level_teacher_sums_as_subset_proof": False, "uses_physical_kv_deletion": False}


def _scheduler_metadata(
    trace: StageBRefreshDecisionArtifact,
    utility_raw: torch.Tensor,
    observed_mask: torch.Tensor,
    max_greedy_group_size: int,
) -> dict[str, bool | float | int | str]:
    observed_values = utility_raw[observed_mask]
    group_size = min(max_greedy_group_size, int(observed_values.numel()))
    singleton_sum = float(observed_values[:group_size].sum().item()) if group_size > 0 else 0.0
    return {**dict(trace.scheduler_metadata), "interaction_diagnostic": "small_greedy_singleton_sum", "interaction_diagnostic_group_size": group_size, "interaction_diagnostic_singleton_sum": singleton_sum, "interaction_diagnostic_trainable": False, "interaction_diagnostic_proves_optimal_subset": False}


def _coverage_metadata(observed_mask: torch.Tensor) -> dict[str, float | int | str]:
    observed_count = int(observed_mask.sum().item())
    total_count = int(observed_mask.numel())
    return {"label_coverage": "sparse_singleton", "observed_count": observed_count, "total_count": total_count, "observed_fraction": observed_count / total_count}


def _observed_mask(request: StageBFiniteTeacherRequest) -> torch.Tensor:
    if request.observed_mask is None:
        raise RecordSchemaError("observed_mask", "required for finite singleton labels", "missing")
    observed_mask = request.observed_mask
    expected_shape = (len(request.trace_record.layer_indices), len(request.trace_record.candidate_positions))
    if observed_mask.dtype != torch.bool or tuple(observed_mask.shape) != expected_shape:
        raise RecordSchemaError("observed_mask", f"torch.bool shape {expected_shape}", f"{observed_mask.dtype}:{tuple(observed_mask.shape)}")
    if not bool(torch.any(observed_mask)):
        raise RecordSchemaError("observed_mask", "at least one observed singleton", "empty")
    return observed_mask.clone()


def _target_ids(trace: StageBRefreshDecisionArtifact) -> torch.Tensor:
    token_ids = torch.tensor(tuple(target.token_id for target in trace.dense_pseudo_targets), dtype=torch.long)
    if token_ids.numel() != len(trace.active_query_positions):
        raise RecordSchemaError("dense_pseudo_targets", "one token id per active query", str(token_ids.numel()))
    return token_ids


def _signed_normalize(values: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    normalized = torch.zeros_like(values)
    observed = values[observed_mask]
    scale = observed.abs().max()
    if float(scale.item()) == 0.0:
        scale = torch.tensor(1.0, dtype=values.dtype)
    normalized[observed_mask] = observed / scale
    return normalized


def _trace_replay_request(record: StageBRefreshDecisionArtifact) -> StageBFiniteTeacherRequest:
    payload = _finite_replay_payload(record)
    model = _PersistedReplayModel(payload=payload)
    return StageBFiniteTeacherRequest(trace_record=record, executor=StageBPartialRefreshExecutor(model), current_cache=payload.current_cache, observed_mask=record.observed_mask)


def _finite_replay_payload(record: StageBRefreshDecisionArtifact) -> StageBFiniteReplayPayload:
    if record.finite_replay_payload is None:
        raise RecordSchemaError("finite_replay_payload", "persisted current/dense cache replay tensors", "missing")
    return record.finite_replay_payload


@dataclass(frozen=True, slots=True)
class _PersistedReplayModel:
    payload: StageBFiniteReplayPayload

    def recompute_full_layer_path(self, input_ids: torch.Tensor) -> StageBLayerPathReplay:
        if input_ids.numel() != self.payload.dense_cache.sequence_length:
            raise RecordSchemaError("input_ids", f"{self.payload.dense_cache.sequence_length} replay positions", str(input_ids.numel()))
        return StageBLayerPathReplay(logits=self.logits_from_layer_path(self.payload.dense_cache), layer_path=self.payload.dense_cache)

    def logits_from_layer_path(self, layer_path: StageBLayerPathCache) -> torch.Tensor:
        final_hidden = layer_path.hidden_states[-1]
        projection = self.payload.logit_projection.to(dtype=final_hidden.dtype, device=final_hidden.device)
        context_projection = self.payload.context_projection.to(dtype=final_hidden.dtype, device=final_hidden.device)
        bias = self.payload.logit_bias.to(dtype=final_hidden.dtype, device=final_hidden.device)
        return final_hidden @ projection + final_hidden.mean(dim=0) @ context_projection + bias


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        paths = (path,) if path.suffix == ".pt" else ()
    elif path.exists():
        paths = tuple(sorted(path.glob("*.pt")))
    else:
        raise RecordSchemaError("trace", "existing file or directory", str(path))
    if not paths:
        raise RecordSchemaError("trace", "at least one .pt record", str(path))
    return paths


def _save_finite_label(labels: StageBFiniteTeacherLabels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = labels.artifact.to_payload()
    payload["kl_secondary"] = labels.kl_secondary.detach().cpu()
    torch.save(payload, path)
