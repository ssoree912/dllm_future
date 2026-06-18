from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from .oracle_capture import OracleCapture, OracleCaptureConfig, oracle_capture_context
from .records import RecordSchemaError

ReplayFn = Callable[[OracleCapture], torch.Tensor]


@dataclass(frozen=True, slots=True)
class GradReplayResult:
    key_grads: dict[int, torch.Tensor]
    value_grads: dict[int, torch.Tensor]


def run_grad_enabled_replay(
    replay: ReplayFn,
    *,
    layer_indices: tuple[int, ...],
    parameters: Iterable[torch.nn.Parameter] = (),
) -> GradReplayResult:
    parameter_states = _freeze_parameters(tuple(parameters))
    capture = OracleCapture(OracleCaptureConfig(retain_grad=True, layer_indices=layer_indices))
    try:
        with torch.enable_grad(), oracle_capture_context(capture):
            objective = replay(capture)
        if objective.dim() != 0:
            raise RecordSchemaError("gradient objective", "scalar tensor", tuple(objective.shape))
        objective.backward()
        return _collect_grads(capture)
    finally:
        _restore_parameters(parameter_states)


def _freeze_parameters(
    parameters: tuple[torch.nn.Parameter, ...],
) -> tuple[tuple[torch.nn.Parameter, bool], ...]:
    states: list[tuple[torch.nn.Parameter, bool]] = []
    for parameter in parameters:
        states.append((parameter, parameter.requires_grad))
        parameter.grad = None
        parameter.requires_grad_(False)
    return tuple(states)


def _restore_parameters(states: tuple[tuple[torch.nn.Parameter, bool], ...]) -> None:
    for parameter, requires_grad in states:
        parameter.grad = None
        parameter.requires_grad_(requires_grad)


def _collect_grads(capture: OracleCapture) -> GradReplayResult:
    if not capture.post_cache_kv:
        raise RecordSchemaError("post_cache_kv", "at least one captured layer", "missing")
    key_grads: dict[int, torch.Tensor] = {}
    value_grads: dict[int, torch.Tensor] = {}
    for layer_idx, snapshots in capture.post_cache_kv.items():
        snapshot = snapshots[-1]
        if snapshot.key_states.grad is None:
            raise RecordSchemaError("key_states.grad", "non-null gradient", "missing")
        if snapshot.value_states.grad is None:
            raise RecordSchemaError("value_states.grad", "non-null gradient", "missing")
        key_grads[layer_idx] = snapshot.key_states.grad.detach().cpu().clone()
        value_grads[layer_idx] = snapshot.value_states.grad.detach().cpu().clone()
    return GradReplayResult(key_grads=key_grads, value_grads=value_grads)
