from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

import torch
import torch.nn.functional as F

from .llada_remote_code import should_trust_remote_code
from .llada_replay import run_grad_enabled_replay
from .oracle_capture import OracleCapture
from .oracle_records import OracleRecord
from .records import RecordSchemaError, expect_confirmed_token_ids

DEFAULT_GRADIENT_MODEL_PATH: Final = "GSAI-ML/LLaDA-8B-Base"
REAL_GRADIENT_CAPTURE: Final = "post_cache_kv"
REAL_GRADIENT_OBJECTIVE: Final = "real_llada_confirmed_logprob"


class GradientReplayOutput(Protocol):
    logits: torch.Tensor


class GradientReplayModel(Protocol):
    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]: ...

    def eval(self) -> GradientReplayModel: ...

    def get_input_embeddings(self) -> torch.nn.Module: ...

    def __call__(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        output_attentions: bool | None = None,
        use_cache: bool | None = None,
    ) -> GradientReplayOutput: ...


GradientModelFactory: TypeAlias = Callable[[str], GradientReplayModel]


@dataclass(frozen=True, slots=True)
class LLaDAGradientReplay:
    model: GradientReplayModel

    def signal_tensors(self, record: OracleRecord) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = tuple(self.model.parameters())
        input_ids = record.input_ids.reshape(1, -1).to(device=_parameter_device(parameters), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        key_rows: list[torch.Tensor] = []
        value_rows: list[torch.Tensor] = []
        for decode_offset in range(int(record.decode_indices.numel())):
            replay = self._replay_fn(
                input_ids=input_ids,
                attention_mask=attention_mask,
                record=record,
                decode_offset=decode_offset,
            )
            result = run_grad_enabled_replay(
                replay,
                layer_indices=record.layer_indices,
                parameters=parameters,
            )
            key_rows.append(_stack_layer_grads("key_states.grad", result.key_grads, record))
            value_rows.append(_stack_layer_grads("value_states.grad", result.value_grads, record))
        return torch.stack(key_rows, dim=1), torch.stack(value_rows, dim=1)

    def _replay_fn(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        record: OracleRecord,
        decode_offset: int,
    ) -> Callable[[OracleCapture], torch.Tensor]:
        def replay(capture: OracleCapture) -> torch.Tensor:
            del capture
            with torch.no_grad():
                seed_embeds = self.model.get_input_embeddings()(input_ids)
            inputs_embeds = seed_embeds.detach().requires_grad_(True)
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=False,
                output_attentions=False,
                use_cache=False,
            )
            decode_index = int(record.decode_indices[decode_offset].item())
            logits = outputs.logits[0, decode_index].to(torch.float32)
            target = _confirmed_target(record, decode_offset, vocab_size=int(logits.numel()))
            return F.log_softmax(logits, dim=-1)[target]

        return replay


def load_gradient_replay_model(model_path: str) -> GradientReplayModel:
    if not torch.cuda.is_available():
        raise RecordSchemaError("gradient replay device", "CUDA available", "cuda unavailable")
    from src.models import LLaDAModelLM

    trust_remote_code = should_trust_remote_code(model_path)
    model = LLaDAModelLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda")
    model.eval()
    return model


def gradient_model_path(record: OracleRecord) -> str:
    raw = record.metadata.get("model_path", DEFAULT_GRADIENT_MODEL_PATH)
    match raw:
        case str(value) if value:
            return value
        case _:
            return DEFAULT_GRADIENT_MODEL_PATH


def _parameter_device(parameters: tuple[torch.nn.Parameter, ...]) -> torch.device:
    for parameter in parameters:
        return parameter.device
    return torch.device("cpu")


def _stack_layer_grads(
    name: str,
    layer_grads: dict[int, torch.Tensor],
    record: OracleRecord,
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    for layer_idx in record.layer_indices:
        grad = layer_grads.get(layer_idx)
        if grad is None:
            raise RecordSchemaError(name, f"layer {layer_idx} gradient", "missing")
        rows.append(_flatten_post_cache_grad(name, grad, record=record))
    return torch.stack(rows, dim=0)


def _flatten_post_cache_grad(
    name: str,
    grad: torch.Tensor,
    *,
    record: OracleRecord,
) -> torch.Tensor:
    if grad.dim() != 4:
        raise RecordSchemaError(name, "rank 4 [batch, heads, seq, head_dim]", tuple(grad.shape))
    if record.active_seq_idx.numel() != 1:
        raise RecordSchemaError("active_seq_idx", "exactly one active sequence", tuple(record.active_seq_idx.shape))
    active_idx = int(record.active_seq_idx.item())
    if active_idx < 0 or active_idx >= grad.size(0):
        raise RecordSchemaError("active_seq_idx", f"value in [0, {grad.size(0)})", str(active_idx))
    selected = grad[active_idx].to(torch.float32)
    seq_len = int(record.input_ids.numel())
    if selected.size(1) != seq_len:
        raise RecordSchemaError(name, f"seq length {seq_len}", tuple(grad.shape))
    return selected.permute(1, 0, 2).reshape(seq_len, selected.size(0) * selected.size(2))


def _confirmed_target(record: OracleRecord, decode_offset: int, *, vocab_size: int) -> int:
    expect_confirmed_token_ids(record.confirmed_token_ids, vocab_size=vocab_size)
    return int(record.confirmed_token_ids[decode_offset].item())
