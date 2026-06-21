from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from .records import Metadata, RecordSchemaError
from .stagea_records import StageACandidatePosition, StageADecisionProtocol, StageAHorizonEvent, StageATeacherLabelArtifact

@dataclass(frozen=True, slots=True)
class StageAGradientCapture:
    post_cache_keys: torch.Tensor | None
    post_cache_values: torch.Tensor | None
    visibility_logits: torch.Tensor | None
    active_query_positions: tuple[int, ...]
    output_projection: torch.Tensor | None = None
    key_grads: torch.Tensor | None = None
    value_grads: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class StageAToyGradientReplay:
    record: StageATeacherLabelArtifact
    capture: StageAGradientCapture
    model: torch.nn.Module


def build_toy_gradient_replay(seed: int = 0) -> StageAToyGradientReplay:
    generator = torch.Generator().manual_seed(seed)
    layer_count, seq_len, hidden_dim, vocab_size = 2, 7, 4, 128
    model = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.randn(vocab_size, hidden_dim, generator=torch.Generator().manual_seed(seed + 101)) / 5.0)
    keys = torch.randn(layer_count, seq_len, hidden_dim, generator=generator)
    values = torch.randn(layer_count, seq_len, hidden_dim, generator=generator)
    visibility = torch.randn(layer_count, 2, seq_len, seq_len, generator=generator)
    record = _toy_stagea_record(layer_count=layer_count)
    capture = StageAGradientCapture(
        post_cache_keys=keys,
        post_cache_values=values,
        visibility_logits=visibility,
        active_query_positions=(3, 4),
        output_projection=model.weight.detach().clone(),
    )
    return StageAToyGradientReplay(record=record, capture=capture, model=model)


def build_gradient_teacher_label(
    record: StageATeacherLabelArtifact,
    capture: StageAGradientCapture,
    *,
    model: torch.nn.Module | None = None,
) -> StageATeacherLabelArtifact:
    _clear_parameter_grads(model)
    try:
        keys, values = _post_cache_kv(capture)
        candidate_positions = tuple(candidate.position for candidate in record.candidate_positions)
        if not candidate_positions:
            raise RecordSchemaError("candidate_positions", "non-empty", "empty")
        _expect_positions_in_range("active_query_positions", capture.active_query_positions, int(keys.size(1)))
        if capture.visibility_logits is not None:
            primary, raw_grad_aux = _gate_gradient_raw(record, capture, values, candidate_positions)
            signal, capture_mode = "gate_grad", "gate_visibility"
        else:
            primary, raw_grad_aux = _gradxkv_raw(capture, keys, values, candidate_positions)
            signal, capture_mode = "gradxkv", "post_cache_gradxkv"
        _expect_finite_tensor("gradient utility_raw", primary)
        _expect_finite_tensor("gradient raw_grad_aux", raw_grad_aux)
        normalized = torch.softmax(primary.to(torch.float32), dim=1)
        _expect_finite_tensor("gradient utility_normalized", normalized)
        return _label_from_record(record, primary, normalized, signal, capture_mode, raw_grad_aux)
    finally:
        _clear_parameter_grads(model)


def _gate_gradient_raw(
    record: StageATeacherLabelArtifact,
    capture: StageAGradientCapture,
    values: torch.Tensor,
    candidate_positions: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    visibility = _visibility_logits(capture, values)
    projection = _output_projection(capture, values)
    _expect_positions_in_range("candidate_positions", candidate_positions, int(visibility.size(3)))
    gate = torch.zeros((visibility.size(0), len(candidate_positions)), dtype=visibility.dtype, device=visibility.device)
    gate.requires_grad_(True)
    replay_values = values.detach().clone().requires_grad_(True)
    adjusted = visibility.detach().clone()
    candidate_index = torch.tensor(candidate_positions, dtype=torch.long, device=visibility.device)
    for layer_index in range(int(visibility.size(0))):
        for query_position in capture.active_query_positions:
            adjusted[layer_index, :, query_position, candidate_index] += gate[layer_index].view(1, -1)
    objective = _confirmed_logprob_objective(record, adjusted, replay_values, projection, capture.active_query_positions)
    objective.backward()
    if gate.grad is None or replay_values.grad is None:
        raise RecordSchemaError("gradient replay", "visibility gate and post-cache value gradients", "missing")
    gate_grad = gate.grad
    value_grad = replay_values.grad
    raw_grad_aux = value_grad.norm(dim=-1).index_select(dim=1, index=candidate_index)
    return gate_grad.detach().abs().to(torch.float32), raw_grad_aux.detach().to(torch.float32)


def _gradxkv_raw(
    capture: StageAGradientCapture,
    keys: torch.Tensor,
    values: torch.Tensor,
    candidate_positions: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    key_grads = _gradient_tensor("key_grads", capture.key_grads, keys.shape)
    value_grads = _gradient_tensor("value_grads", capture.value_grads, values.shape)
    candidate_index = torch.tensor(candidate_positions, dtype=torch.long, device=keys.device)
    _expect_positions_in_range("candidate_positions", candidate_positions, int(keys.size(1)))
    key_signal = (keys.detach() * key_grads.detach()).abs().sum(dim=-1)
    value_signal = (values.detach() * value_grads.detach()).abs().sum(dim=-1)
    raw = (key_signal + value_signal).index_select(dim=1, index=candidate_index).to(torch.float32)
    raw_grad_aux = (key_grads.norm(dim=-1) + value_grads.norm(dim=-1)).index_select(dim=1, index=candidate_index)
    return raw, raw_grad_aux.to(torch.float32)


def _confirmed_logprob_objective(
    record: StageATeacherLabelArtifact,
    visibility: torch.Tensor,
    values: torch.Tensor,
    projection: torch.Tensor,
    active_query_positions: tuple[int, ...],
) -> torch.Tensor:
    objective = torch.zeros((), dtype=visibility.dtype, device=visibility.device)
    for layer_index in range(int(visibility.size(0))):
        for event_index, event in enumerate(record.horizon_events):
            query_position = active_query_positions[event_index % len(active_query_positions)]
            attention = torch.softmax(visibility[layer_index, :, query_position, :], dim=-1)
            context = torch.matmul(attention, values[layer_index]).mean(dim=0)
            token_logits = torch.matmul(projection, context)
            objective = objective + torch.log_softmax(token_logits, dim=0)[event.token_id]
    return objective


def _label_from_record(
    record: StageATeacherLabelArtifact,
    raw: torch.Tensor,
    normalized: torch.Tensor,
    signal: str,
    capture_mode: str,
    raw_grad_aux: torch.Tensor,
) -> StageATeacherLabelArtifact:
    return StageATeacherLabelArtifact(
        sample_id=record.sample_id,
        dataset_name=record.dataset_name,
        split=record.split,
        model_name=record.model_name,
        decoding_config_hash=record.decoding_config_hash,
        input_ids=record.input_ids,
        prompt_len=record.prompt_len,
        block_index=record.block_index,
        decision_step=record.decision_step,
        candidate_scope=record.candidate_scope,
        candidate_positions=record.candidate_positions,
        protected_prompt_positions=record.protected_prompt_positions,
        protected_active_positions=record.protected_active_positions,
        decision_protocol=record.decision_protocol,
        horizon_events=record.horizon_events,
        layer_indices=record.layer_indices,
        teacher_name=signal,
        utility_raw=raw.detach().cpu(),
        utility_normalized=normalized.detach().cpu(),
        observed_mask=torch.ones_like(raw, dtype=torch.bool).cpu(),
        valid_layer_flags=torch.ones(len(record.layer_indices), dtype=torch.bool),
        raw_scale_summary=_scale_summary(raw),
        cost_metadata=_cost_metadata(signal, capture_mode, raw_grad_aux),
        coverage_metadata={"observed_fraction": 1.0},
    )


def _post_cache_kv(capture: StageAGradientCapture) -> tuple[torch.Tensor, torch.Tensor]:
    keys = _required_tensor("post_cache_kv", capture.post_cache_keys, 3)
    values = _required_tensor("post_cache_kv", capture.post_cache_values, 3)
    if keys.shape != values.shape:
        raise RecordSchemaError("post_cache_kv", str(tuple(keys.shape)), tuple(values.shape))
    return keys, values


def _visibility_logits(capture: StageAGradientCapture, values: torch.Tensor) -> torch.Tensor:
    visibility = _required_tensor("visibility_logits", capture.visibility_logits, 4)
    if visibility.size(0) != values.size(0) or visibility.size(2) != values.size(1) or visibility.size(3) != values.size(1):
        raise RecordSchemaError("visibility_logits", "[layers, heads, seq, seq] aligned to post-cache K/V", tuple(visibility.shape))
    if not torch.is_floating_point(visibility):
        raise RecordSchemaError("visibility_logits", "floating tensor", str(visibility.dtype))
    return visibility


def _output_projection(capture: StageAGradientCapture, values: torch.Tensor) -> torch.Tensor:
    projection = _required_tensor("output_projection", capture.output_projection, 2)
    if projection.size(1) != values.size(2):
        raise RecordSchemaError("output_projection", f"hidden dim {values.size(2)}", tuple(projection.shape))
    return projection.detach().to(device=values.device, dtype=values.dtype)


def _gradient_tensor(name: str, tensor: torch.Tensor | None, expected: torch.Size) -> torch.Tensor:
    value = _required_tensor(name, tensor, 3)
    if value.shape != expected:
        raise RecordSchemaError(name, str(tuple(expected)), tuple(value.shape))
    return value.to(dtype=torch.float32)


def _required_tensor(name: str, tensor: torch.Tensor | None, rank: int) -> torch.Tensor:
    if tensor is None:
        raise RecordSchemaError(name, f"rank {rank} tensor", "missing")
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))
    _expect_finite_tensor(name, tensor)
    return tensor


def _expect_positions_in_range(name: str, values: Iterable[int], upper_bound: int) -> None:
    positions = tuple(values)
    if not positions:
        raise RecordSchemaError(name, f"non-empty values in [0, {upper_bound})", "empty")
    invalid = tuple(value for value in positions if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= upper_bound)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", invalid)


def _expect_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise RecordSchemaError(name, "finite tensor", "nonfinite")


def _clear_parameter_grads(model: torch.nn.Module | None) -> None:
    if model is not None:
        for parameter in model.parameters():
            parameter.grad = None


def _scale_summary(values: torch.Tensor) -> Metadata:
    return {
        "min": _finite_metadata_float("raw_scale_summary", "min", values.min()),
        "max": _finite_metadata_float("raw_scale_summary", "max", values.max()),
        "mean": _finite_metadata_float("raw_scale_summary", "mean", values.mean()),
    }


def _cost_metadata(signal: str, capture_mode: str, raw_grad_aux: torch.Tensor) -> Metadata:
    return {
        "primary_signal": signal,
        "capture_mode": capture_mode,
        "objective": "dense_confirmed_token_logprob_sum",
        "reduction": "absolute_gradient_by_layer_candidate",
        "raw_grad_norm_aux_mean": _finite_metadata_float("cost_metadata", "raw_grad_norm_aux_mean", raw_grad_aux.mean()),
        "raw_grad_norm_aux_max": _finite_metadata_float("cost_metadata", "raw_grad_norm_aux_max", raw_grad_aux.max()),
        "raw_grad_primary": False,
        "parameter_grads_accumulated": False,
    }


def _finite_metadata_float(metadata_name: str, key: str, value: torch.Tensor) -> float:
    if not bool(torch.isfinite(value)):
        raise RecordSchemaError(f"{metadata_name} metadata", f"finite JSON float for {key}", "nonfinite")
    return float(value)


def _toy_stagea_record(*, layer_count: int) -> StageATeacherLabelArtifact:
    raw = torch.zeros((layer_count, 3), dtype=torch.float32)
    candidates = (StageACandidatePosition(position=2, region="decoded_prefix"), StageACandidatePosition(position=5, region="masked_suffix"), StageACandidatePosition(position=6, region="masked_suffix"))
    horizons = (StageAHorizonEvent(position=3, token_id=22, event_step=1), StageAHorizonEvent(position=4, token_id=23, event_step=2))
    return StageATeacherLabelArtifact(
        sample_id="toy-gradient",
        dataset_name="toy",
        split="test",
        model_name="toy-stagea-gradient",
        decoding_config_hash="toy-gradient-hash",
        input_ids=torch.tensor([11, 12, 21, 22, 23, 24, 25], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=candidates,
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([3, 4], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=horizons,
        layer_indices=tuple(range(layer_count)),
        teacher_name="dense_trace",
        utility_raw=raw,
        utility_normalized=torch.softmax(raw, dim=1),
        observed_mask=torch.ones_like(raw, dtype=torch.bool),
        valid_layer_flags=torch.ones(layer_count, dtype=torch.bool),
        raw_scale_summary=_scale_summary(raw),
        cost_metadata={"oracle_mode": "dense_semi_ar_rollout", "backend": "toy"},
        coverage_metadata={"observed_fraction": 1.0},
    )
