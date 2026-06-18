from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from .llada_backend import _load_model_and_tokenizer
from .oracle_decode import OracleDecodeConfig
from .oracle_records import OracleRecord
from .records import RecordSchemaError


class LogitsOutput(Protocol):
    logits: torch.Tensor


class ForwardModel(Protocol):
    device: torch.device

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        output_attentions: bool,
        use_cache: bool,
    ) -> LogitsOutput: ...


class MaskTokenizer(Protocol):
    mask_token_id: int | None


@dataclass(frozen=True, slots=True)
class LooModelBundle:
    model: ForwardModel
    mask_token_id: int


@dataclass(frozen=True, slots=True)
class _CandidateGroup:
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class _SyntheticLogitsOutput:
    logits: torch.Tensor


class _SyntheticTeacherForcedModel:
    device = torch.device("cpu")

    def __init__(self, *, vocab_size: int) -> None:
        self._vocab_size = vocab_size

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        output_attentions: bool,
        use_cache: bool,
    ) -> LogitsOutput:
        del attention_mask, output_hidden_states, output_attentions, use_cache
        logits = torch.zeros(
            (*input_ids.shape, self._vocab_size),
            dtype=torch.float32,
            device=input_ids.device,
        )
        token_ids = (input_ids.to(torch.long) % self._vocab_size).unsqueeze(-1)
        return _SyntheticLogitsOutput(logits=logits.scatter(dim=-1, index=token_ids, value=4.0))


def candidate_group_count(record: OracleRecord, *, group_size: int) -> int:
    return len(_candidate_groups(record, group_size=group_size))


def default_loo_model_bundle(record: OracleRecord, *, mask_token_id: int | None = None) -> LooModelBundle:
    backend = record.metadata.get("oracle_backend")
    if backend is None:
        raise RecordSchemaError("oracle_backend", "synthetic|llada", "missing")
    if not isinstance(backend, str):
        raise RecordSchemaError("oracle_backend", "str", type(backend).__name__)
    match backend:
        case "llada":
            model_path = _metadata_str(record, "model_path")
            model, tokenizer = _load_model_and_tokenizer(
                model_path=model_path,
                config=OracleDecodeConfig(
                    backend="llada",
                    model_path=model_path,
                    model_name=record.model_name,
                    attention_impl=_metadata_str(record, "attention_impl"),
                    layer_indices=record.layer_indices,
                ),
            )
            return LooModelBundle(
                model=model,
                mask_token_id=_resolve_mask_token_id(mask_token_id, tokenizer=tokenizer),
            )
        case "synthetic":
            return LooModelBundle(
                model=_SyntheticTeacherForcedModel(vocab_size=int(record.logits_full.shape[-1])),
                mask_token_id=_resolve_mask_token_id(mask_token_id),
            )
        case unsupported:
            raise RecordSchemaError("oracle_backend", "synthetic|llada", unsupported)


def grouped_loo_divergence(
    record: OracleRecord,
    *,
    group_size: int,
    model: ForwardModel | None = None,
    mask_token_id: int | None = None,
) -> torch.Tensor:
    groups = _candidate_groups(record, group_size=group_size)
    bundle = _model_bundle(record, model=model, mask_token_id=mask_token_id)
    return _grouped_loo_divergence(record, groups=groups, bundle=bundle)


def grouped_loo_divergence_with_bundle(
    record: OracleRecord,
    *,
    group_size: int,
    bundle: LooModelBundle,
) -> torch.Tensor:
    groups = _candidate_groups(record, group_size=group_size)
    return _grouped_loo_divergence(record, groups=groups, bundle=bundle)


def _candidate_groups(record: OracleRecord, *, group_size: int) -> tuple[_CandidateGroup, ...]:
    if group_size <= 0:
        raise RecordSchemaError("loo_group_size", "> 0", str(group_size))
    candidate_count = int(record.candidate_indices.numel())
    return tuple(
        _CandidateGroup(start=start, stop=min(start + group_size, candidate_count))
        for start in range(0, candidate_count, group_size)
    )


def _model_bundle(
    record: OracleRecord,
    *,
    model: ForwardModel | None,
    mask_token_id: int | None,
) -> LooModelBundle:
    if model is None:
        return default_loo_model_bundle(record, mask_token_id=mask_token_id)
    return LooModelBundle(model=model, mask_token_id=_resolve_mask_token_id(mask_token_id))


def _metadata_str(record: OracleRecord, key: str) -> str:
    value = record.metadata.get(key, "")
    if not isinstance(value, str) or not value:
        raise RecordSchemaError(key, "non-empty str", type(value).__name__)
    return value


def _resolve_mask_token_id(
    mask_token_id: int | None,
    *,
    tokenizer: MaskTokenizer | None = None,
) -> int:
    if mask_token_id is not None:
        return int(mask_token_id)
    if tokenizer is None:
        return 0
    token_id = tokenizer.mask_token_id
    if token_id is None:
        raise RecordSchemaError("mask_token_id", "tokenizer mask token", "missing")
    return int(token_id)


def _grouped_loo_divergence(
    record: OracleRecord,
    *,
    groups: tuple[_CandidateGroup, ...],
    bundle: LooModelBundle,
) -> torch.Tensor:
    input_ids = record.input_ids.to(device=bundle.model.device, dtype=torch.long)
    candidate_indices = record.candidate_indices.to(device=bundle.model.device, dtype=torch.long)
    decode_indices = record.decode_indices.to(device=bundle.model.device, dtype=torch.long)
    batched = input_ids.repeat(len(groups), 1)
    for row, group in enumerate(groups):
        offsets = torch.arange(group.start, group.stop, dtype=torch.long, device=bundle.model.device)
        positions = candidate_indices.index_select(dim=0, index=offsets)
        batched[row, positions] = bundle.mask_token_id
    attention_mask = torch.ones_like(batched, dtype=torch.long, device=bundle.model.device)
    with torch.no_grad():
        outputs = bundle.model(
            input_ids=batched,
            attention_mask=attention_mask,
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
        )
    ablated_logits = outputs.logits.index_select(dim=1, index=decode_indices).to(torch.float32)
    full_logits = record.logits_full.to(device=bundle.model.device, dtype=torch.float32)
    _expect_ablation_shape(full_logits=full_logits, ablated_logits=ablated_logits)
    group_kl = _kl_full_to_ablated(full_logits=full_logits, ablated_logits=ablated_logits)
    return _broadcast_group_kl(record, groups=groups, group_kl=group_kl, device=bundle.model.device)


def _expect_ablation_shape(*, full_logits: torch.Tensor, ablated_logits: torch.Tensor) -> None:
    expected = (ablated_logits.size(0), *full_logits.shape)
    if tuple(ablated_logits.shape) != tuple(expected):
        raise RecordSchemaError("ablated_logits", str(expected), tuple(ablated_logits.shape))


def _kl_full_to_ablated(*, full_logits: torch.Tensor, ablated_logits: torch.Tensor) -> torch.Tensor:
    full_log_probs = F.log_softmax(full_logits, dim=-1)
    ablated_log_probs = F.log_softmax(ablated_logits, dim=-1)
    return (full_log_probs.exp().unsqueeze(0) * (full_log_probs.unsqueeze(0) - ablated_log_probs)).sum(dim=-1)


def _broadcast_group_kl(
    record: OracleRecord,
    *,
    groups: tuple[_CandidateGroup, ...],
    group_kl: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    divergence = torch.zeros(
        (len(record.layer_indices), record.decode_indices.numel(), record.input_ids.numel()),
        dtype=torch.float32,
        device=device,
    )
    candidate_indices = record.candidate_indices.to(device=device, dtype=torch.long)
    for row, group in enumerate(groups):
        offsets = torch.arange(group.start, group.stop, dtype=torch.long, device=device)
        positions = candidate_indices.index_select(dim=0, index=offsets)
        values = group_kl[row].view(1, -1, 1).expand(len(record.layer_indices), -1, positions.numel())
        divergence[:, :, positions] = values
    return divergence.clamp_min(0.0).detach().cpu()
