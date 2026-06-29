from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch

from src.frame import Frame

from .runtime_refresh_cache import RefreshCacheConfig, _selected_offsets
from .runtime_student_refresh_cache import RuntimeStudentRefreshValueCache
from .stagea_retention_features import build_runtime_stagea_retention_features
from .stagea_retention_student import StageARetentionStudentScorer
from .stageb_refresh_contracts import StageBMixedCacheState
from .two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask


class RuntimeTwoStudentCache(RuntimeStudentRefreshValueCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        retention_checkpoint: str | Path,
        student_checkpoint: str | Path,
        retention_ratio: float | None = None,
        retention_keep_count: int | None = None,
        budget: int = 4,
        full_refresh_period: int = 16,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
        block_length: int,
    ) -> None:
        super().__init__(
            model_config,
            student_checkpoint=student_checkpoint,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=mask_token_id,
            block_length=block_length,
        )
        has_ratio = retention_ratio is not None
        has_count = retention_keep_count is not None
        if has_ratio == has_count:
            from .records import RecordSchemaError
            raise RecordSchemaError("retention budget", "exactly one of ratio/count", str((has_ratio, has_count)))
        self._retention_checkpoint = Path(retention_checkpoint)
        self._retention_ratio = retention_ratio
        self._retention_keep_count = retention_keep_count
        self._retention_scorer: StageARetentionStudentScorer | None = None
        self._retention_keep_mask: torch.Tensor | None = None
        # Fail-closed: verify the retention checkpoint is valid on construction.
        _ = self._retention_scorer_for_device(torch.device("cpu"))

    def _retention_scorer_for_device(self, device: torch.device) -> StageARetentionStudentScorer:
        if self._retention_scorer is None:
            self._retention_scorer = StageARetentionStudentScorer.from_pretrained(
                self._retention_checkpoint, device=device
            )
        else:
            current = next(self._retention_scorer.parameters()).device
            if current != device:
                self._retention_scorer.to(device)
        return self._retention_scorer

    def on_block_start(self, block_mask: torch.Tensor, frame: Frame) -> None:
        super().on_block_start(block_mask, frame)
        if self._response_age is None:
            return
        generated = frame.generated_tokens
        device = generated.device
        batch = generated.size(0)
        response_len = generated.size(-1)
        prompt_len = frame.prompts.size(-1)

        age = self._response_age.to(device)
        last_ref = (
            self._last_refresh_step.to(device)
            if self._last_refresh_step is not None
            else torch.zeros_like(generated, dtype=torch.long)
        )
        cache_state = StageBMixedCacheState(
            mixed_cache_policy="two_student",
            cache_age=age,
            last_refresh_step=last_ref,
        )

        try:
            retention_features = build_runtime_stagea_retention_features(frame, block_mask, cache_state)
        except Exception:
            self._retention_keep_mask = torch.ones(batch, response_len, dtype=torch.bool, device=device)
            return

        scorer = self._retention_scorer_for_device(device)
        with torch.no_grad():
            layer_scores = scorer.score_candidates(features=retention_features)

        active_positions = tuple(
            int(prompt_len + i)
            for i in range(response_len)
            if bool(block_mask[0, i].item())
        )
        policy_config = TwoStudentPolicyConfig(
            batch_size=batch,
            prompt_length=prompt_len,
            response_length=response_len,
            refresh_budget=max(self.budget, 1),
            retention_ratio=self._retention_ratio,
            retention_keep_count=self._retention_keep_count,
            active_query_positions=active_positions,
        )
        decision = select_retention_keep_mask(
            layer_scores,
            retention_features.candidate_positions,
            policy_config,
        )
        self._retention_keep_mask = decision.keep_mask.to(device)

    def _select_response_offsets(self, block_mask: torch.Tensor, frame: Frame) -> torch.Tensor:
        generated = frame.generated_tokens
        if self._response_age is None or self._response_age.shape != generated.shape:
            self._response_age = torch.zeros_like(generated, dtype=torch.long)
        if self._last_refresh_step is None or self._last_refresh_step.shape != generated.shape:
            self._last_refresh_step = torch.zeros_like(generated, dtype=torch.long)
        if self._previous_student_score is None or self._previous_student_score.shape != generated.shape:
            self._previous_student_score = torch.zeros_like(generated, dtype=torch.float32)

        self._response_age = self._response_age + 1
        student = self._student_for_device(generated.device)
        features = self._runtime_features(block_mask=block_mask, frame=frame)
        with torch.no_grad():
            layer_scores = student.score_candidates(features=features)
        scores = layer_scores.mean(dim=0).view_as(generated)
        forced = block_mask.to(dtype=torch.bool)
        ranked_scores = scores.masked_fill(forced, -torch.inf)

        if self._retention_keep_mask is not None:
            keep = self._retention_keep_mask
            if keep.shape != ranked_scores.shape:
                keep = keep[: ranked_scores.size(0)]
            ranked_scores = ranked_scores.masked_fill(~keep, -torch.inf)

        n_finite = int(torch.isfinite(ranked_scores).sum(dim=1).max().item())
        topk = min(max(self.budget, 0), n_finite)
        selected = forced.clone()
        if topk > 0:
            topk_result = torch.topk(ranked_scores, k=topk, dim=1)
            finite_sel = torch.isfinite(topk_result.values)
            for row in range(selected.size(0)):
                valid = topk_result.indices[row][finite_sel[row]]
                if valid.numel() > 0:
                    selected[row].scatter_(0, valid, True)
        selected_offsets = _selected_offsets(selected)
        self._response_age = self._response_age.masked_fill(selected, 0)
        current_step = frame.steps.max(dim=-1, keepdim=True).values.clamp_min(0)
        self._last_refresh_step = torch.where(selected, current_step.expand_as(generated), self._last_refresh_step)
        self._previous_student_score = scores.detach()
        return selected_offsets

    @contextmanager
    def attention(self, layer_idx, x, q_proj, k_proj, v_proj, attention_mask=None):
        if self._retention_keep_mask is not None:
            attention_mask = _add_retention_to_mask(x, attention_mask, self._retention_keep_mask, self._prompt_length or 0)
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
