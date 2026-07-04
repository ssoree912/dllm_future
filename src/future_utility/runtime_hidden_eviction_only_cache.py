from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from src.cache.base import AttentionContext, CacheState
from src.frame import Frame

from .records import RecordSchemaError
from .runtime_eviction_only_cache import _keep_ratio_from_eviction_ratio
from .runtime_refresh_cache import RefreshCacheConfig, RuntimeRefreshValueCache, _selected_offsets
from .runtime_retention_only_cache import _add_retention_to_mask
from .stageb_hidden_student import StageBHiddenStudentScorer
from .stageb_hidden_student_features import DEFAULT_PRIOR_DIM, StageBHiddenStudentFeatures
from .two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask


@dataclass(frozen=True, slots=True)
class RuntimeHiddenFeatureBatch:
    features: StageBHiddenStudentFeatures
    candidate_positions: torch.Tensor


class RuntimeHiddenEvictionOnlyCache(RuntimeRefreshValueCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        student_checkpoint: str | Path,
        eviction_ratio: float | None = None,
        keep_count: int | None = None,
        budget: int = 0,
        full_refresh_period: int = 0,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
        block_length: int,
    ) -> None:
        if budget != 0:
            raise RecordSchemaError("budget", "0 for hidden eviction-only", str(budget))
        if full_refresh_period != 0:
            raise RecordSchemaError("full_refresh_period", "0 for hidden eviction-only", str(full_refresh_period))
        retention_ratio = _keep_ratio_from_eviction_ratio(eviction_ratio)
        if (retention_ratio is None) == (keep_count is None):
            raise RecordSchemaError("retention budget", "exactly one of ratio/count", str((retention_ratio, keep_count)))
        super().__init__(
            model_config,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=mask_token_id,
        )
        self._block_length = int(block_length)
        self._retention_ratio = retention_ratio
        self._retention_keep_count = keep_count
        self._student_checkpoint = Path(student_checkpoint)
        self._student_scorer: StageBHiddenStudentScorer | None = None
        self._retention_keep_mask: torch.Tensor | None = None
        self._block_mask: torch.Tensor | None = None
        self._frame: Frame | None = None
        _ = self._student_scorer_for_device(torch.device("cpu"))

    def _student_scorer_for_device(self, device: torch.device) -> StageBHiddenStudentScorer:
        if self._student_scorer is None:
            self._student_scorer = StageBHiddenStudentScorer.from_pretrained(
                self._student_checkpoint,
                device=device,
            )
            return self._student_scorer
        current = next(self._student_scorer.parameters()).device
        if current != device:
            self._student_scorer.to(device)
        return self._student_scorer

    def on_block_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        self._retention_keep_mask = None
        self._block_mask = block_mask.to(dtype=torch.bool)
        self._frame = frame.as_batch()

    def on_step_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        self._block_mask = block_mask.to(dtype=torch.bool)
        self._frame = frame.as_batch()
        super().on_step_start(block_mask, frame)

    def _select_response_offsets(self, block_mask: torch.Tensor, frame: Frame) -> torch.Tensor:
        generated = frame.generated_tokens
        if self._response_age is None or self._response_age.shape != generated.shape:
            self._response_age = torch.zeros_like(generated, dtype=torch.long)
        self._response_age = self._response_age + 1
        selected = block_mask.to(dtype=torch.bool)
        self._response_age = self._response_age.masked_fill(selected, 0)
        return _selected_offsets(selected)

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
        if self.state is CacheState.DECODE:
            self._update_keep_mask(layer_idx, x)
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
        self._block_mask = None
        self._frame = None
        super().reset()

    def _update_keep_mask(self, layer_idx: int, x: torch.Tensor) -> None:
        scorer = self._student_scorer_for_device(x.device)
        if layer_idx not in scorer.spec.layer_indices:
            return
        if self._block_mask is None or self._frame is None:
            return
        try:
            batch = _runtime_hidden_features(
                x=x,
                frame=self._frame,
                block_mask=self._block_mask,
                layer_idx=layer_idx,
                prior_dim=scorer.spec.prior_dim,
                block_length=self._block_length,
                mask_token_id=self._mask_token_id,
            )
        except RecordSchemaError:
            self._retention_keep_mask = torch.ones(
                x.size(0),
                x.size(1) - self._prompt_length,
                dtype=torch.bool,
                device=x.device,
            )
            return
        with torch.no_grad():
            layer_scores = scorer.score_candidates(features=batch.features)
        active_positions = _active_positions(self._prompt_length, self._block_mask)
        decision = select_retention_keep_mask(
            layer_scores,
            batch.candidate_positions,
            TwoStudentPolicyConfig(
                batch_size=x.size(0),
                prompt_length=self._prompt_length,
                response_length=x.size(1) - self._prompt_length,
                refresh_budget=1,
                retention_ratio=self._retention_ratio,
                retention_keep_count=self._retention_keep_count,
                active_query_positions=active_positions,
            ),
        )
        self._retention_keep_mask = decision.keep_mask.to(x.device)


def _runtime_hidden_features(
    *,
    x: torch.Tensor,
    frame: Frame,
    block_mask: torch.Tensor,
    layer_idx: int,
    prior_dim: int,
    block_length: int,
    mask_token_id: int,
) -> RuntimeHiddenFeatureBatch:
    if x.size(0) != 1:
        raise RecordSchemaError("batch_size", "1 for hidden eviction-only", str(x.size(0)))
    prompt_len = frame.prompts.size(-1)
    response_len = frame.generated_tokens.size(-1)
    candidate_offsets = torch.nonzero(~block_mask[0], as_tuple=True)[0].to(device=x.device)
    active_offsets = torch.nonzero(block_mask[0], as_tuple=True)[0].to(device=x.device)
    if candidate_offsets.numel() == 0:
        raise RecordSchemaError("candidate_positions", "non-empty response non-active pool", "empty")
    if active_offsets.numel() == 0:
        raise RecordSchemaError("active_query_positions", "non-empty active block", "empty")
    candidate_abs = candidate_offsets + prompt_len
    active_abs = active_offsets + prompt_len
    return RuntimeHiddenFeatureBatch(
        features=StageBHiddenStudentFeatures(
            candidate_hidden=x[0, candidate_abs].to(dtype=torch.float32).unsqueeze(0),
            active_summary=x[0, active_abs].to(dtype=torch.float32).mean(dim=0, keepdim=True),
            scalar_priors=_scalar_priors(
                frame=frame,
                candidate_offsets=candidate_offsets,
                active_offsets=active_offsets,
                prior_dim=prior_dim,
                block_length=block_length,
                mask_token_id=mask_token_id,
            ).unsqueeze(0).to(device=x.device),
            layer_indices=torch.tensor([layer_idx], dtype=torch.long, device=x.device),
        ),
        candidate_positions=candidate_abs.to(dtype=torch.long),
    )


def _scalar_priors(
    *,
    frame: Frame,
    candidate_offsets: torch.Tensor,
    active_offsets: torch.Tensor,
    prior_dim: int,
    block_length: int,
    mask_token_id: int,
) -> torch.Tensor:
    if prior_dim < 0 or prior_dim > DEFAULT_PRIOR_DIM:
        raise RecordSchemaError("prior_dim", f"[0, {DEFAULT_PRIOR_DIM}]", str(prior_dim))
    prompt_len = frame.prompts.size(-1)
    seq_len = max(prompt_len + frame.generated_tokens.size(-1), 1)
    active_center = prompt_len + active_offsets.to(dtype=torch.float32).mean()
    positions = prompt_len + candidate_offsets.to(dtype=torch.float32)
    relative = (positions - active_center) / float(seq_len)
    frame_offsets = candidate_offsets.to(device=frame.generated_tokens.device)
    tokens = frame.generated_tokens[0].index_select(0, frame_offsets).to(device=candidate_offsets.device)
    decoded = tokens.ne(mask_token_id).to(dtype=torch.float32)
    masked = 1.0 - decoded
    block_index = int(active_offsets.min().item()) // max(block_length, 1)
    progress = torch.full_like(relative, float(block_index + 1) / float(block_index + 2))
    return torch.stack((relative, relative.abs(), decoded, masked, progress), dim=-1)[:, :prior_dim]


def _active_positions(prompt_len: int, block_mask: torch.Tensor) -> tuple[int, ...]:
    offsets = torch.nonzero(block_mask[0], as_tuple=True)[0]
    return tuple(int(prompt_len + offset) for offset in offsets.tolist())
