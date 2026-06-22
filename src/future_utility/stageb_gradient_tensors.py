from __future__ import annotations

from dataclasses import dataclass

import torch

from .records import RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact


@dataclass(frozen=True, slots=True)
class StageBCacheTensorBundle:
    key_states: torch.Tensor
    value_states: torch.Tensor
    attention_outputs: torch.Tensor
    ffn_outputs: torch.Tensor
    hidden_states: torch.Tensor

    def __post_init__(self) -> None:
        shape = _expect_cache_component("key_states", self.key_states)
        for name, tensor in named_components(self):
            _expect_shape(name, shape, _expect_cache_component(name, tensor))


@dataclass(frozen=True, slots=True)
class StageBGradientTeacherCapture:
    cached_cache: StageBCacheTensorBundle | None
    fresh_cache: StageBCacheTensorBundle | None
    cache_gradients: StageBCacheTensorBundle | None
    gradient_source: str
    finite_teacher_utility: torch.Tensor | None = None


def named_components(bundle: StageBCacheTensorBundle) -> tuple[tuple[str, torch.Tensor], ...]:
    return (
        ("key_states", bundle.key_states),
        ("value_states", bundle.value_states),
        ("attention_outputs", bundle.attention_outputs),
        ("ffn_outputs", bundle.ffn_outputs),
        ("hidden_states", bundle.hidden_states),
    )


def components(bundle: StageBCacheTensorBundle) -> tuple[torch.Tensor, ...]:
    return tuple(tensor for _, tensor in named_components(bundle))


def required_bundle(name: str, bundle: StageBCacheTensorBundle | None) -> StageBCacheTensorBundle:
    if bundle is None:
        raise RecordSchemaError(name, "cache tensor bundle", "missing")
    return bundle


def expect_compatible_bundle(
    name: str,
    actual: StageBCacheTensorBundle,
    expected: StageBCacheTensorBundle,
) -> None:
    for (component_name, actual_tensor), expected_tensor in zip(
        named_components(actual),
        components(expected),
        strict=True,
    ):
        _expect_shape(f"{name}.{component_name}", tuple(expected_tensor.shape), tuple(actual_tensor.shape))


def subtract_bundles(fresh: StageBCacheTensorBundle, cached: StageBCacheTensorBundle) -> StageBCacheTensorBundle:
    return StageBCacheTensorBundle(
        key_states=fresh.key_states - cached.key_states,
        value_states=fresh.value_states - cached.value_states,
        attention_outputs=fresh.attention_outputs - cached.attention_outputs,
        ffn_outputs=fresh.ffn_outputs - cached.ffn_outputs,
        hidden_states=fresh.hidden_states - cached.hidden_states,
    )


def signed_gradient_dot(
    artifact: StageBRefreshDecisionArtifact,
    gradients: StageBCacheTensorBundle,
    delta: StageBCacheTensorBundle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    candidates = tuple(candidate.position for candidate in artifact.candidate_positions)
    shape = (len(artifact.layer_indices), len(candidates))
    signed = torch.zeros(shape, dtype=torch.float32)
    grad_norm = torch.zeros(shape, dtype=torch.float32)
    delta_norm = torch.zeros(shape, dtype=torch.float32)
    cosine = torch.zeros(shape, dtype=torch.float32)
    for layer_column, layer_index in enumerate(artifact.layer_indices):
        _expect_layer_index(layer_index, gradients)
        for candidate_column, position in enumerate(candidates):
            _expect_position(position, gradients)
            dot, grad_sq, delta_sq = _component_stats(gradients, delta, layer_index, position)
            grad_value = torch.sqrt(grad_sq)
            delta_value = torch.sqrt(delta_sq)
            norm_product = grad_value * delta_value
            signed[layer_column, candidate_column] = -dot
            grad_norm[layer_column, candidate_column] = grad_value
            delta_norm[layer_column, candidate_column] = delta_value
            if float(norm_product.item()) > 0.0:
                cosine[layer_column, candidate_column] = dot / norm_product
    return signed, grad_norm, delta_norm, cosine


def first_order_residual(finite: torch.Tensor | None, signed: torch.Tensor) -> torch.Tensor | None:
    if finite is None:
        return None
    _expect_shape("finite_teacher_utility", tuple(signed.shape), tuple(finite.shape))
    if not torch.is_floating_point(finite) or not bool(torch.isfinite(finite).all()):
        raise RecordSchemaError("finite_teacher_utility", "finite floating tensor", str(finite.dtype))
    return finite.to(torch.float32) - signed


def synthetic_capture(artifact: StageBRefreshDecisionArtifact) -> StageBGradientTeacherCapture:
    layers = len(artifact.layer_indices)
    positions = int(artifact.input_ids.numel())
    shape = (layers, positions, 3)
    base = torch.zeros(shape, dtype=torch.float32)
    fresh = base.clone()
    gradients = torch.zeros(shape, dtype=torch.float32)
    for layer_row, _layer_index in enumerate(artifact.layer_indices):
        for column, candidate in enumerate(artifact.candidate_positions):
            fresh[layer_row, candidate.position] = float((candidate.position + 1) * (layer_row + 1)) / 10.0
            gradients[layer_row, candidate.position] = float(column + 1) / 5.0
    cached = StageBCacheTensorBundle(base, base, base, base, base)
    return StageBGradientTeacherCapture(
        cached_cache=cached,
        fresh_cache=StageBCacheTensorBundle(fresh, fresh, fresh, fresh, fresh),
        cache_gradients=StageBCacheTensorBundle(gradients, gradients, gradients, gradients, gradients),
        gradient_source="synthetic_trace_cache_replay",
    )


def clear_parameter_grads(model: torch.nn.Module | None) -> None:
    if model is not None:
        for parameter in model.parameters():
            parameter.grad = None


def finite_float(name: str, value: torch.Tensor) -> float:
    if not bool(torch.isfinite(value)):
        raise RecordSchemaError(name, "finite JSON float", "nonfinite")
    return float(value)


def _component_stats(
    gradients: StageBCacheTensorBundle,
    delta: StageBCacheTensorBundle,
    layer_index: int,
    position: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dot = torch.zeros((), dtype=torch.float32)
    grad_sq = torch.zeros((), dtype=torch.float32)
    delta_sq = torch.zeros((), dtype=torch.float32)
    for gradient_component, delta_component in zip(components(gradients), components(delta), strict=True):
        grad_row = gradient_component[layer_index, position].to(torch.float32)
        delta_row = delta_component[layer_index, position].to(torch.float32)
        dot = dot + torch.sum(grad_row * delta_row)
        grad_sq = grad_sq + torch.sum(grad_row * grad_row)
        delta_sq = delta_sq + torch.sum(delta_row * delta_row)
    return dot, grad_sq, delta_sq


def _expect_cache_component(name: str, tensor: torch.Tensor) -> tuple[int, int, int]:
    if tensor.dim() != 3:
        raise RecordSchemaError(name, "rank 3 [layers, positions, width]", tuple(tensor.shape))
    if not torch.is_floating_point(tensor) or not bool(torch.isfinite(tensor).all()):
        raise RecordSchemaError(name, "finite floating tensor", str(tensor.dtype))
    return (int(tensor.size(0)), int(tensor.size(1)), int(tensor.size(2)))


def _expect_layer_index(layer_index: int, bundle: StageBCacheTensorBundle) -> None:
    if isinstance(layer_index, bool) or layer_index < 0 or layer_index >= bundle.key_states.size(0):
        raise RecordSchemaError("layer_indices", f"values in [0, {bundle.key_states.size(0)})", str(layer_index))


def _expect_position(position: int, bundle: StageBCacheTensorBundle) -> None:
    if isinstance(position, bool) or position < 0 or position >= bundle.key_states.size(1):
        raise RecordSchemaError("candidate_positions", f"values in [0, {bundle.key_states.size(1)})", str(position))


def _expect_shape(name: str, expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), str(actual))
