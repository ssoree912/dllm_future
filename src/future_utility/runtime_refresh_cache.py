from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol, assert_never

import torch
import torch.nn as nn

from src.cache.base import AttentionContext, CacheState
from src.cache.dllm_cache import dLLMCache
from src.frame import Frame


class RefreshCacheConfig(Protocol):
    num_attention_heads: int
    num_key_value_heads: int


class RuntimeRefreshValueCache(dLLMCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        budget: int = 4,
        full_refresh_period: int = 16,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
    ) -> None:
        super().__init__(
            model_config,
            kp=prompt_refresh_period,
            kr=full_refresh_period,
            rou=0.0,
        )
        self.budget = budget
        self.full_refresh_period = full_refresh_period
        self._mask_token_id = mask_token_id
        self._response_age: torch.Tensor | None = None
        self._selected_response_offsets: torch.Tensor | None = None

    @property
    def selected_response_offsets(self) -> torch.Tensor | None:
        return self._selected_response_offsets

    def on_step_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        current_steps = frame.steps.max(-1, keepdim=True).values
        self._prompt_length = frame.prompts.size(-1)
        match self.state:
            case CacheState.PREFILL:
                self.refresh_prompt = self.refresh_response = True
                self._response_age = torch.zeros_like(frame.generated_tokens, dtype=torch.long)
                self._selected_response_offsets = None
            case CacheState.DECODE:
                self.refresh_prompt = bool(((current_steps + 1) % self.kp)[0].item() == 0)
                self.refresh_response = bool(
                    self.full_refresh_period > 0
                    and ((current_steps + 1) % self.full_refresh_period)[0].item() == 0
                )
                self._selected_response_offsets = self._select_response_offsets(block_mask, frame)
            case unreachable:
                assert_never(unreachable)

    @contextmanager
    def attention(
        self,
        layer_idx: int,
        x: torch.Tensor,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        attention_mask: torch.Tensor | None = None,
    ) -> Iterator[AttentionContext]:
        prefill = self.state is CacheState.PREFILL
        if self.refresh_response or layer_idx == 0 or prefill:
            with super().attention(
                layer_idx,
                x,
                q_proj,
                k_proj,
                v_proj,
                attention_mask,
            ) as ctx:
                yield ctx
            return
        selected = self._selected_response_offsets
        if selected is None:
            raise RuntimeError("Runtime refresh offsets must be selected before attention.")

        x_prompt = x[:, : self._prompt_length]
        x_response = x[:, self._prompt_length :]
        if selected.size(0) != x_response.size(0):
            selected = selected[self.active_seq_mask]
        B, _, C = x_response.shape
        refresh_index = selected + self._prompt_length
        if self.refresh_prompt:
            prompt_index = torch.arange(self._prompt_length, device=x.device).unsqueeze(0).expand(B, -1)
            selected_x = torch.gather(x_response, 1, selected.unsqueeze(-1).expand(-1, -1, C))
            x_refresh = torch.cat((x_prompt, selected_x), dim=1)
            refresh_index = torch.cat((prompt_index, refresh_index), dim=1)
        else:
            x_refresh = torch.gather(x_response, 1, selected.unsqueeze(-1).expand(-1, -1, C))

        q_heads = int(self.model_config.num_attention_heads)
        kv_heads = int(self.model_config.num_key_value_heads)
        q = self.split_heads(q_proj(x_refresh), q_heads)
        k = self.split_heads(k_proj(x_refresh), kv_heads)
        v = self.split_heads(v_proj(x_refresh), kv_heads)
        active_rows = torch.where(self.active_seq_mask)[0]
        self.active_q_mask = torch.zeros(
            B,
            self._prompt_length + x_response.size(1),
            dtype=torch.bool,
            device=x.device,
        ).scatter_(1, refresh_index, True)
        self._refresh_index = refresh_index
        self._cache_kwargs = {
            "active_rows": active_rows,
            "cache_position": refresh_index,
            "value_cache_position": refresh_index,
        }
        ctx = AttentionContext(q=q, k=k, v=v, attention_mask=attention_mask)
        if (
            attention_mask is not None
            and attention_mask.dim() == 4
            and attention_mask.size(-2) != q.size(-2)
        ):
            ctx.attention_mask = attention_mask[:, 0][self.active_q_mask].view(
                q.size(0),
                q.size(-2),
                attention_mask.size(-1),
            )[:, None]
        yield ctx
        self._cache_kwargs = None

        if ctx.o is None:
            raise RuntimeError("The attention output is not set in the context.")
        row_indices = active_rows.unsqueeze(-1).expand_as(refresh_index)
        self.attn_cache[layer_idx][row_indices, refresh_index] = ctx.o
        ctx.o = self.attn_cache[layer_idx][self.active_seq_mask]

    def _select_response_offsets(self, block_mask: torch.Tensor, frame: Frame) -> torch.Tensor:
        generated = frame.generated_tokens
        if self._response_age is None or self._response_age.shape != generated.shape:
            self._response_age = torch.zeros_like(generated, dtype=torch.long)
        self._response_age = self._response_age + 1
        confidence = frame.confidence
        if confidence is None:
            confidence = torch.zeros_like(generated, dtype=torch.float32)
        decoded = generated.ne(self._mask_token_id).to(dtype=torch.float32)
        uncertainty = torch.where(
            torch.isfinite(confidence),
            1.0 - confidence.clamp(0.0, 1.0),
            torch.ones_like(confidence),
        )
        forced = block_mask.to(dtype=torch.bool)
        scores = self._response_age.to(dtype=torch.float32) + decoded + uncertainty
        scores = scores.masked_fill(forced, -torch.inf)
        topk = min(max(self.budget, 0), scores.size(1))
        selected = forced.clone()
        if topk > 0 and torch.isfinite(scores).any():
            selected.scatter_(1, torch.topk(scores, k=topk, dim=1).indices, True)
        selected_offsets = _selected_offsets(selected)
        self._response_age = self._response_age.masked_fill(selected, 0)
        return selected_offsets


def _selected_offsets(mask: torch.Tensor) -> torch.Tensor:
    counts = mask.sum(dim=1)
    max_count = int(counts.max().item())
    if max_count == 0:
        return torch.zeros(mask.size(0), 0, dtype=torch.long, device=mask.device)
    offsets = []
    for row in mask:
        row_offsets = torch.nonzero(row, as_tuple=True)[0]
        if row_offsets.numel() < max_count:
            source = (
                row_offsets[-1:]
                if row_offsets.numel() > 0
                else torch.zeros(1, dtype=torch.long, device=mask.device)
            )
            pad = source.expand(max_count - row_offsets.numel())
            row_offsets = torch.cat((row_offsets, pad))
        offsets.append(row_offsets)
    return torch.stack(offsets)
