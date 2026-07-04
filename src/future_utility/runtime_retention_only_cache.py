from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

from src.cache.base import AttentionContext
from src.frame import Frame

from .records import RecordSchemaError
from .runtime_refresh_cache import RefreshCacheConfig, RuntimeRefreshValueCache, _selected_offsets
from .stagea_retention_features import build_runtime_stagea_retention_features
from .stagea_retention_student import StageARetentionStudentScorer
from .stageb_refresh_contracts import StageBMixedCacheState
from .two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask


class RuntimeRetentionOnlyCache(RuntimeRefreshValueCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        retention_checkpoint: str | Path,
        retention_ratio: float | None = None,
        retention_keep_count: int | None = None,
        budget: int = 0,
        full_refresh_period: int = 0,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
        block_length: int,
    ) -> None:
        if budget != 0:
            raise RecordSchemaError("budget", "0 for retention-only eviction", str(budget))
        if full_refresh_period != 0:
            raise RecordSchemaError("full_refresh_period", "0 for retention-only eviction", str(full_refresh_period))
        if (retention_ratio is None) == (retention_keep_count is None):
            raise RecordSchemaError("retention budget", "exactly one of ratio/count", str((retention_ratio, retention_keep_count)))
        super().__init__(
            model_config,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=mask_token_id,
        )
        self._block_length = block_length
        self._retention_checkpoint = Path(retention_checkpoint)
        self._retention_ratio = retention_ratio
        self._retention_keep_count = retention_keep_count
        self._retention_scorer: StageARetentionStudentScorer | None = None
        self._retention_keep_mask: torch.Tensor | None = None
        _ = self._retention_scorer_for_device(torch.device("cpu"))

    def _retention_scorer_for_device(self, device: torch.device) -> StageARetentionStudentScorer:
        if self._retention_scorer is None:
            self._retention_scorer = StageARetentionStudentScorer.from_pretrained(
                self._retention_checkpoint,
                device=device,
            )
            return self._retention_scorer
        current = next(self._retention_scorer.parameters()).device
        if current != device:
            self._retention_scorer.to(device)
        return self._retention_scorer

    def on_block_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        if self._response_age is None:
            self._retention_keep_mask = None
            return
        generated = frame.generated_tokens
        device = generated.device
        batch = generated.size(0)
        response_len = generated.size(-1)
        prompt_len = frame.prompts.size(-1)
        age = self._response_age.to(device)
        cache_state = StageBMixedCacheState(
            mixed_cache_policy="retention_only",
            cache_age=age,
            last_refresh_step=torch.zeros_like(generated, dtype=torch.long),
        )
        try:
            retention_features = build_runtime_stagea_retention_features(frame, block_mask, cache_state)
        except RecordSchemaError:
            self._retention_keep_mask = torch.ones(batch, response_len, dtype=torch.bool, device=device)
            return

        scorer = self._retention_scorer_for_device(device)
        with torch.no_grad():
            layer_scores = scorer.score_candidates(features=retention_features)

        active_positions = tuple(
            int(prompt_len + index)
            for index in range(response_len)
            if bool(block_mask[0, index].item())
        )
        decision = select_retention_keep_mask(
            layer_scores,
            retention_features.candidate_positions,
            TwoStudentPolicyConfig(
                batch_size=batch,
                prompt_length=prompt_len,
                response_length=response_len,
                refresh_budget=1,
                retention_ratio=self._retention_ratio,
                retention_keep_count=self._retention_keep_count,
                active_query_positions=active_positions,
            ),
        )
        self._retention_keep_mask = decision.keep_mask.to(device)

    def _select_response_offsets(self, block_mask: torch.Tensor, frame: Frame) -> torch.Tensor:
        generated = frame.generated_tokens
        if self._response_age is None or self._response_age.shape != generated.shape:
            self._response_age = torch.zeros_like(generated, dtype=torch.long)
        self._response_age = self._response_age + 1
        selected = block_mask.to(dtype=torch.bool)
        selected_offsets = _selected_offsets(selected)
        self._response_age = self._response_age.masked_fill(selected, 0)
        return selected_offsets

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
        if self._retention_keep_mask is not None:
            attention_mask = _add_retention_to_mask(
                x,
                attention_mask,
                self._retention_keep_mask,
                self._prompt_length,
            )
        with super().attention(layer_idx, x, q_proj, k_proj, v_proj, attention_mask) as ctx:
            yield ctx

    def reset(self) -> None:
        self._retention_keep_mask = None
        super().reset()


def _add_retention_to_mask(
    x: torch.Tensor,
    attention_mask: torch.Tensor | None,
    keep_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor | None:
    batch, seq_len, _ = x.shape
    dtype = x.dtype
    device = x.device
    response_len = seq_len - prompt_len
    if response_len <= 0:
        return attention_mask
    km = keep_mask[:batch, : min(keep_mask.size(-1), response_len)]
    dropped = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    dropped[:, prompt_len : prompt_len + km.size(-1)] = ~km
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
