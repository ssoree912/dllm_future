"""Training-free PROMPT/context-KV eviction cache for a long-context NIAH diagnostic.

Unlike every other cache in this repo (which protects the prompt and evicts *response*
tokens), this cache evicts *prompt* keys — the regime where KV eviction actually has
headroom (H2O / SnapKV / Sparse-dLLM). It is a diagnostic tool: eviction is applied as an
additive ``-inf`` bias on dropped prompt-key columns (logical eviction, the standard
accuracy-under-eviction proxy); it does not physically free KV memory.

Four keep-set policies, all at a matched budget ``K = floor(keep_ratio * prompt_len)`` and
all fixed once at prefill:

- ``full``          : keep every prompt key (== the no-eviction baseline / sanity check).
- ``recency``       : keep ``sink_tokens`` sinks + the most recent ``K - sink`` prompt keys.
- ``attention``     : keep the top-``K`` prompt keys by attention mass received from the
                      masked response ("observation") query rows during the prefill forward
                      — a SnapKV / Sparse-dLLM lower bound. THIS is the decisive baseline.
- ``oracle_needle`` : sinks + a marker-anchored window over the needle sentence + recency
                      fill to budget ``K`` — the ceiling (needle retention == 100%).

The gap ``oracle_needle - attention`` is the diagnostic: large ⇒ a learned prompt-scorer has
headroom the attention heuristic misses; ~0 ⇒ attention already captures it (direction dead).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
import torch.nn as nn

from src.cache.base import AttentionContext, CacheState, dCache
from src.frame import Frame

PromptEvictionPolicy = Literal["full", "recency", "attention", "oracle_needle"]
_POLICIES: frozenset[str] = frozenset({"full", "recency", "attention", "oracle_needle"})


class RuntimePromptEvictionCache(dCache):
    def __init__(
        self,
        model_config,
        *,
        policy: PromptEvictionPolicy = "full",
        keep_ratio: float | None = 0.5,
        keep_count: int | None = None,
        sink_tokens: int = 4,
        marker_token_ids: list[int] | None = None,
        needle_window: int = 24,
        mask_token_id: int | None = None,
        block_length: int | None = None,
    ) -> None:
        super().__init__(model_config)
        if policy not in _POLICIES:
            raise ValueError(f"unknown policy {policy!r}; expected one of {sorted(_POLICIES)}")
        if policy != "full" and (keep_ratio is None) == (keep_count is None):
            raise ValueError("exactly one of keep_ratio / keep_count is required")
        if policy == "oracle_needle" and not marker_token_ids:
            raise ValueError("oracle_needle policy requires marker_token_ids")
        self._policy: PromptEvictionPolicy = policy
        self._keep_ratio = keep_ratio
        self._keep_count = keep_count
        self._sink_tokens = int(sink_tokens)
        self._marker_ids = list(marker_token_ids) if marker_token_ids else None
        self._needle_window = int(needle_window)
        self._block_length = block_length  # accepted for config parity; unused

        self._prompt_length: int | None = None
        self._prompt_ids: torch.Tensor | None = None
        self._keep_mask: torch.Tensor | None = None  # (1, prompt_len) bool, True == keep
        self._attn_mass: torch.Tensor | None = None  # (prompt_len,) float
        self._q_heads = int(model_config.num_attention_heads)
        self._kv_heads = int(model_config.num_key_value_heads)

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self._prompt_length = None
        self._prompt_ids = None
        self._keep_mask = None
        self._attn_mass = None
        super().reset()

    def on_step_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        prompts = frame.prompts
        if prompts.size(0) != 1:
            raise ValueError(
                "RuntimePromptEvictionCache supports batch_size=1 (per-sample prompt "
                f"lengths differ); got batch {prompts.size(0)}"
            )
        prompt_len = int(prompts.size(-1))
        if self._prompt_length != prompt_len:
            # New sample (or first step): (re)initialise per-prompt state.
            self._prompt_length = prompt_len
            self._prompt_ids = prompts[0].detach().to("cpu")
            self._keep_mask = None
            self._attn_mass = None
        # Policies that need no attention statistics can be built immediately.
        if self._policy in ("full", "recency", "oracle_needle") and self._keep_mask is None:
            self._keep_mask = self._build_keep_mask(prompts.device)

    # --------------------------------------------------------------- attention hook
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
        # Lazily finalise the attention-policy keep-set once prefill mass is collected.
        if (
            self._policy == "attention"
            and self._keep_mask is None
            and self.state is CacheState.DECODE
            and self._attn_mass is not None
        ):
            self._keep_mask = self._build_keep_mask(x.device)

        if self._keep_mask is not None:
            attention_mask = _add_prompt_mask(
                x, attention_mask, self._keep_mask, self._prompt_length or 0
            )

        with super().attention(layer_idx, x, q_proj, k_proj, v_proj, attention_mask) as ctx:
            if (
                self._policy == "attention"
                and self.state is CacheState.PREFILL
                and self._prompt_length
            ):
                self._accumulate_attn_mass(ctx.q, ctx.k)
            yield ctx

    # ----------------------------------------------------------------- attention mass
    def _accumulate_attn_mass(self, q: torch.Tensor, k: torch.Tensor) -> None:
        # q, k: (B=1, H, T, Dh). Score attention from response (masked) query rows onto
        # prompt key columns — the SnapKV "observation window" signal.
        prompt_len = self._prompt_length or 0
        if q.size(0) != 1 or q.size(-2) <= prompt_len:
            return
        if self._kv_heads != self._q_heads:  # GQA: expand kv heads to match q heads
            repeat = self._q_heads // self._kv_heads
            k = k.repeat_interleave(repeat, dim=1)
        head_dim = q.size(-1)
        q_resp = q[:, :, prompt_len:, :].float()  # (1, H, R, Dh)
        k_all = k.float()  # (1, H, T, Dh)
        scores = torch.matmul(q_resp, k_all.transpose(-1, -2)) / math.sqrt(head_dim)
        probs = torch.softmax(scores, dim=-1)  # (1, H, R, T)
        mass = probs[..., :prompt_len].sum(dim=(0, 1, 2))  # (prompt_len,)
        mass = mass.detach().to("cpu")
        if self._attn_mass is None:
            self._attn_mass = mass
        else:
            self._attn_mass = self._attn_mass + mass

    # ------------------------------------------------------------------- keep-set
    def _keep_budget(self, prompt_len: int) -> int:
        if self._keep_count is not None:
            k = self._keep_count
        else:
            k = int(math.floor((self._keep_ratio or 0.0) * prompt_len))
        return max(1, min(prompt_len, k))

    def _build_keep_mask(self, device: torch.device) -> torch.Tensor:
        prompt_len = self._prompt_length or 0
        keep = torch.zeros(prompt_len, dtype=torch.bool)
        if self._policy == "full":
            keep[:] = True
            return keep.unsqueeze(0).to(device)

        budget = self._keep_budget(prompt_len)
        sinks = min(self._sink_tokens, prompt_len)

        if self._policy == "recency":
            keep[:sinks] = True
            recent = max(0, budget - sinks)
            if recent > 0:
                keep[prompt_len - recent :] = True
        elif self._policy == "attention":
            mass = self._attn_mass
            if mass is None:  # no prefill stats yet → fall back to keep-all this step
                keep[:] = True
                return keep.unsqueeze(0).to(device)
            topk = torch.topk(mass[:prompt_len], k=min(budget, prompt_len)).indices
            keep[topk] = True
        elif self._policy == "oracle_needle":
            forced = torch.zeros(prompt_len, dtype=torch.bool)
            forced[:sinks] = True
            span = self._locate_needle(prompt_len)
            if span is not None:
                forced[span[0] : span[1]] = True
            keep |= forced
            remaining = budget - int(keep.sum().item())
            # Fill remaining budget with the most recent non-forced positions.
            idx = prompt_len - 1
            while remaining > 0 and idx >= 0:
                if not keep[idx]:
                    keep[idx] = True
                    remaining -= 1
                idx -= 1

        return keep.unsqueeze(0).to(device)

    def _locate_needle(self, prompt_len: int) -> tuple[int, int] | None:
        ids = self._prompt_ids
        marker = self._marker_ids
        if ids is None or not marker:
            return None
        seq = ids.tolist()
        m = len(marker)
        for start in range(0, len(seq) - m + 1):
            if seq[start : start + m] == marker:
                end = min(prompt_len, start + self._needle_window)
                return (start, end)
        return None


def _add_prompt_mask(
    x: torch.Tensor,
    attention_mask: torch.Tensor | None,
    keep_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor | None:
    """Add ``-inf`` to dropped PROMPT key columns (mirror of the response-side
    ``_add_retention_to_mask`` but writing ``~keep`` into the prompt slice)."""
    batch, seq_len, _ = x.shape
    dtype = x.dtype
    device = x.device
    if prompt_len <= 0:
        return attention_mask
    km = keep_mask[:batch, : min(keep_mask.size(-1), prompt_len)]
    dropped = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    dropped[:, : km.size(-1)] = ~km.to(device)
    drop_value = torch.finfo(dtype).min
    additive = torch.where(
        dropped.unsqueeze(1).unsqueeze(2),
        torch.full((batch, 1, 1, seq_len), drop_value, dtype=dtype, device=device),
        torch.zeros(batch, 1, 1, seq_len, dtype=dtype, device=device),
    )
    if attention_mask is None:
        return additive
    if attention_mask.dim() == 2:
        attention_mask = attention_mask[:, None, None, :]
    return attention_mask + additive
