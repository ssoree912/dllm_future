from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch
import torch.nn.functional as F

from .records import RecordSchemaError
from .stagea_gradient import StageAGradientCapture, build_gradient_teacher_label
from .stagea_records import StageATeacherLabelArtifact, save_stagea_label_artifact
from .stagea_trace import load_stagea_trace_record

LOO_TEACHER_NAME: Final = "loo_delta_nll_singleton"
LOO_POLICY_SINGLETON_SPARSE: Final = "singleton_sparse"
LOO_POLICY_GROUPED_DIAGNOSTIC: Final = "grouped_diagnostic"


@dataclass(frozen=True, slots=True)
class StageALooReplayRequest:
    trace_record: StageATeacherLabelArtifact
    full_logits: torch.Tensor
    dropped_logits: torch.Tensor
    observed_mask: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class StageALooTeacherLabels:
    artifact: StageATeacherLabelArtifact
    kl_secondary: torch.Tensor


def build_singleton_sparse_loo_labels(request: StageALooReplayRequest) -> StageALooTeacherLabels:
    confirmed_token_ids = _confirmed_token_ids(request.trace_record)
    _expect_logits_shape(request, confirmed_token_ids)
    observed_mask = _observed_mask(request)
    delta_nll, kl_secondary = _delta_nll_and_kl(
        full_logits=request.full_logits,
        dropped_logits=request.dropped_logits,
        confirmed_token_ids=confirmed_token_ids,
        observed_mask=observed_mask,
    )
    positive_risk = positive_risk_utility(delta_nll, observed_mask)
    artifact = _label_artifact(request.trace_record, delta_nll, positive_risk, observed_mask, kl_secondary)
    assert_primary_student_trainable_loo(artifact)
    return StageALooTeacherLabels(artifact=artifact, kl_secondary=kl_secondary)


def write_gradient_labels(records: str | Path, out: str | Path) -> dict[str, int | str | list[str]]:
    written: list[Path] = []
    for record_path in _pt_paths(Path(records)):
        record = load_stagea_trace_record(record_path)
        _require_synthetic_replay(record, "gradient_capture")
        artifact = build_gradient_teacher_label(record, _synthetic_gradient_capture(record))
        label_path = Path(out) / f"{record_path.stem}-{artifact.teacher_name}.pt"
        save_stagea_label_artifact(artifact, label_path)
        written.append(label_path)
    return _write_result("gradxkv", written)


def write_loo_labels(records: str | Path, out: str | Path) -> dict[str, int | str | list[str]]:
    written: list[Path] = []
    for record_path in _pt_paths(Path(records)):
        record = load_stagea_trace_record(record_path)
        _require_synthetic_replay(record, "loo_replay_payload")
        labels = build_singleton_sparse_loo_labels(_synthetic_loo_request(record))
        label_path = Path(out) / f"{record_path.stem}-{labels.artifact.teacher_name}.pt"
        save_stagea_label_artifact(labels.artifact, label_path)
        written.append(label_path)
    return _write_result(LOO_TEACHER_NAME, written)


def positive_risk_utility(delta_nll: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    risk = torch.full_like(delta_nll, float("nan"))
    risk[observed_mask] = torch.clamp(delta_nll[observed_mask], min=0.0)
    return risk


def stratified_sparse_observed_mask(layer_count: int, candidate_count: int, max_candidates_per_layer: int) -> torch.Tensor:
    _expect_positive_int("layer_count", layer_count)
    _expect_positive_int("candidate_count", candidate_count)
    _expect_positive_int("max_candidates_per_layer", max_candidates_per_layer)
    observed = torch.zeros((layer_count, candidate_count), dtype=torch.bool)
    sample_count = min(candidate_count, max_candidates_per_layer)
    if sample_count == candidate_count:
        return torch.ones((layer_count, candidate_count), dtype=torch.bool)
    for layer_idx in range(layer_count):
        offset = layer_idx % candidate_count
        for sample_idx in range(sample_count):
            candidate_idx = (offset + sample_idx * candidate_count // sample_count) % candidate_count
            observed[layer_idx, candidate_idx] = True
    return observed


def assert_primary_student_trainable_loo(artifact: StageATeacherLabelArtifact) -> None:
    policy = str(artifact.cost_metadata.get("loo_policy", "missing"))
    has_observed_mask = artifact.observed_mask.dtype == torch.bool and artifact.observed_mask.shape == artifact.utility_raw.shape
    if artifact.teacher_name != LOO_TEACHER_NAME or policy != LOO_POLICY_SINGLETON_SPARSE or not has_observed_mask:
        raise RecordSchemaError(
            "loo primary labels",
            "singleton_sparse observed_mask required for primary LOO",
            f"{artifact.teacher_name}:{policy}",
        )


def _confirmed_token_ids(trace_record: StageATeacherLabelArtifact) -> torch.Tensor:
    return torch.tensor(tuple(event.token_id for event in trace_record.horizon_events), dtype=torch.long)


def _expect_logits_shape(request: StageALooReplayRequest, confirmed_token_ids: torch.Tensor) -> None:
    full_logits = request.full_logits
    dropped_logits = request.dropped_logits
    if full_logits.dim() != 2:
        raise RecordSchemaError("full_logits", "rank 2 [events, vocab]", tuple(full_logits.shape))
    if dropped_logits.dim() != 4:
        raise RecordSchemaError("dropped_logits", "rank 4 [layers, candidates, events, vocab]", tuple(dropped_logits.shape))
    if not torch.is_floating_point(full_logits) or not torch.is_floating_point(dropped_logits):
        raise RecordSchemaError("loo logits", "floating tensors", f"{full_logits.dtype}:{dropped_logits.dtype}")
    expected_shape = (len(request.trace_record.layer_indices), len(request.trace_record.candidate_positions), int(full_logits.size(0)), int(full_logits.size(1)))
    if tuple(dropped_logits.shape) != expected_shape:
        raise RecordSchemaError("dropped_logits", str(expected_shape), tuple(dropped_logits.shape))
    if confirmed_token_ids.numel() != full_logits.size(0):
        raise RecordSchemaError("horizon_events", f"{full_logits.size(0)} confirmed tokens", str(confirmed_token_ids.numel()))
    if torch.any((confirmed_token_ids < 0) | (confirmed_token_ids >= full_logits.size(1))):
        raise RecordSchemaError("horizon token_id", f"values in [0, {full_logits.size(1)})", "out-of-range")


def _observed_mask(request: StageALooReplayRequest) -> torch.Tensor:
    if request.observed_mask is None:
        raise RecordSchemaError("observed_mask", "required for primary LOO", "missing")
    observed_mask = request.observed_mask
    expected_shape = (len(request.trace_record.layer_indices), len(request.trace_record.candidate_positions))
    if observed_mask.dtype != torch.bool or tuple(observed_mask.shape) != expected_shape:
        raise RecordSchemaError("observed_mask", f"torch.bool shape {expected_shape}", f"{observed_mask.dtype}:{tuple(observed_mask.shape)}")
    if not bool(torch.any(observed_mask)):
        raise RecordSchemaError("observed_mask", "at least one observed singleton", "empty")
    return observed_mask


def _delta_nll_and_kl(
    *,
    full_logits: torch.Tensor,
    dropped_logits: torch.Tensor,
    confirmed_token_ids: torch.Tensor,
    observed_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    delta_nll = torch.full(observed_mask.shape, float("nan"), dtype=full_logits.dtype, device=full_logits.device)
    kl_secondary = torch.full_like(delta_nll, float("nan"))
    full_nll = F.cross_entropy(full_logits, confirmed_token_ids.to(full_logits.device), reduction="sum")
    full_prob = F.softmax(full_logits, dim=-1)
    for layer_idx in range(observed_mask.size(0)):
        for candidate_idx in range(observed_mask.size(1)):
            if bool(observed_mask[layer_idx, candidate_idx]):
                dropped = dropped_logits[layer_idx, candidate_idx]
                dropped_nll = F.cross_entropy(dropped, confirmed_token_ids.to(dropped.device), reduction="sum")
                delta_nll[layer_idx, candidate_idx] = dropped_nll - full_nll
                kl_secondary[layer_idx, candidate_idx] = F.kl_div(F.log_softmax(dropped, dim=-1), full_prob.to(dropped.device), reduction="none").sum()
    return delta_nll, kl_secondary


def _label_artifact(
    trace_record: StageATeacherLabelArtifact,
    delta_nll: torch.Tensor,
    positive_risk: torch.Tensor,
    observed_mask: torch.Tensor,
    kl_secondary: torch.Tensor,
) -> StageATeacherLabelArtifact:
    return StageATeacherLabelArtifact(
        sample_id=trace_record.sample_id,
        dataset_name=trace_record.dataset_name,
        split=trace_record.split,
        model_name=trace_record.model_name,
        decoding_config_hash=trace_record.decoding_config_hash,
        input_ids=trace_record.input_ids,
        prompt_len=trace_record.prompt_len,
        block_index=trace_record.block_index,
        decision_step=trace_record.decision_step,
        candidate_scope=trace_record.candidate_scope,
        candidate_positions=trace_record.candidate_positions,
        protected_prompt_positions=trace_record.protected_prompt_positions,
        protected_active_positions=trace_record.protected_active_positions,
        decision_protocol=trace_record.decision_protocol,
        horizon_events=trace_record.horizon_events,
        layer_indices=trace_record.layer_indices,
        teacher_name=LOO_TEACHER_NAME,
        utility_raw=delta_nll,
        utility_normalized=positive_risk,
        observed_mask=observed_mask,
        valid_layer_flags=torch.any(observed_mask, dim=1),
        raw_scale_summary=_summary(delta_nll, observed_mask),
        cost_metadata=_cost_metadata(trace_record, observed_mask, kl_secondary),
        coverage_metadata=_coverage_metadata(observed_mask),
        utility_kl=kl_secondary,
    )


def _cost_metadata(
    trace_record: StageATeacherLabelArtifact,
    observed_mask: torch.Tensor,
    kl_secondary: torch.Tensor,
) -> dict[str, bool | float | int | str]:
    observed_count = int(observed_mask.sum().item())
    metadata = {
        "oracle_mode": str(trace_record.cost_metadata.get("oracle_mode", "unknown")),
        "teacher_name": LOO_TEACHER_NAME,
        "loo_policy": LOO_POLICY_SINGLETON_SPARSE,
        "primary_metric": "delta_nll",
        "secondary_metric": "kl_full_to_drop",
        "kl_secondary_present": True,
        "kl_secondary_mean": float(kl_secondary[observed_mask].mean().item()),
        "num_replays": observed_count,
        "uses_token_replacement": False,
        "uses_physical_kv_deletion": False,
    }
    return metadata


def _coverage_metadata(observed_mask: torch.Tensor) -> dict[str, float | int | str]:
    observed_count = int(observed_mask.sum().item())
    total_count = int(observed_mask.numel())
    return {
        "label_coverage": "sparse_singleton",
        "observed_count": observed_count,
        "total_count": total_count,
        "observed_fraction": observed_count / total_count,
    }


def _summary(values: torch.Tensor, observed_mask: torch.Tensor) -> dict[str, float]:
    observed_values = values[observed_mask]
    return {"min": float(observed_values.min().item()), "max": float(observed_values.max().item()), "mean": float(observed_values.mean().item())}


def _expect_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RecordSchemaError(name, "positive int", str(value))


def _require_synthetic_replay(record: StageATeacherLabelArtifact, payload_name: str) -> None:
    backend = str(record.cost_metadata.get("backend", "missing"))
    if backend != "synthetic":
        raise RecordSchemaError(payload_name, "synthetic trace or explicit replay/capture payload", f"missing for backend {backend}")


def _synthetic_gradient_capture(record: StageATeacherLabelArtifact) -> StageAGradientCapture:
    layer_count, seq_len, hidden_dim = len(record.layer_indices), int(record.input_ids.numel()), 4
    base = torch.arange(layer_count * seq_len * hidden_dim, dtype=torch.float32).reshape(layer_count, seq_len, hidden_dim)
    keys = (base.remainder(17.0) + 1.0) / 17.0
    values = (base.remainder(23.0) + 1.0) / 23.0
    key_grads = torch.flip(keys, dims=(1,)) + 0.05
    value_grads = torch.flip(values, dims=(2,)) + 0.07
    active = tuple(int(item) for item in record.protected_active_positions.tolist())
    return StageAGradientCapture(keys, values, None, active, key_grads=key_grads, value_grads=value_grads)


def _synthetic_loo_request(record: StageATeacherLabelArtifact) -> StageALooReplayRequest:
    token_ids = tuple(event.token_id for event in record.horizon_events)
    vocab_size = max(max(token_ids) + 2, 16)
    event_count = len(token_ids)
    full_logits = torch.zeros((event_count, vocab_size), dtype=torch.float32)
    for event_index, token_id in enumerate(token_ids):
        full_logits[event_index, token_id] = 2.0
    shape = (len(record.layer_indices), len(record.candidate_positions), event_count, vocab_size)
    dropped_logits = full_logits.repeat(shape[0], shape[1], 1, 1)
    for layer_index in range(shape[0]):
        for candidate_index in range(shape[1]):
            penalty = 0.05 * float((layer_index + 1) * (candidate_index + 1))
            for event_index, token_id in enumerate(token_ids):
                dropped_logits[layer_index, candidate_index, event_index, token_id] -= penalty
    observed = stratified_sparse_observed_mask(shape[0], shape[1], max_candidates_per_layer=shape[1])
    return StageALooReplayRequest(record, full_logits, dropped_logits, observed)


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        paths = (path,) if path.suffix == ".pt" else ()
    elif path.exists():
        paths = tuple(sorted(path.glob("*.pt")))
    else:
        raise RecordSchemaError("records", "existing file or directory", str(path))
    if not paths:
        raise RecordSchemaError("records", "at least one .pt record", str(path))
    return paths


def _write_result(signal: str, paths: list[Path]) -> dict[str, int | str | list[str]]:
    if not paths:
        raise RecordSchemaError("records", "at least one trace record", "empty")
    return {"signal": signal, "labels_written": len(paths), "paths": [str(path) for path in paths]}
