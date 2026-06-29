from __future__ import annotations

from pathlib import Path

import torch

from src.frame import Frame

from .runtime_refresh_cache import RefreshCacheConfig, RuntimeRefreshValueCache, _selected_offsets
from .stageb_refresh_student import (
    DEFAULT_FEATURE_DIM,
    StageBRefreshStudentScorer,
    StageBStudentFeatures,
)


class RuntimeStudentRefreshValueCache(RuntimeRefreshValueCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        student_checkpoint: str | Path,
        budget: int = 4,
        full_refresh_period: int = 16,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
        block_length: int,
    ) -> None:
        super().__init__(
            model_config,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=mask_token_id,
        )
        self._student_checkpoint = Path(student_checkpoint)
        self._block_length = block_length
        self._student: StageBRefreshStudentScorer | None = None
        self._last_refresh_step: torch.Tensor | None = None
        self._previous_student_score: torch.Tensor | None = None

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
        topk = min(max(self.budget, 0), ranked_scores.size(1))
        selected = forced.clone()
        if topk > 0 and torch.isfinite(ranked_scores).any():
            selected.scatter_(1, torch.topk(ranked_scores, k=topk, dim=1).indices, True)
        selected_offsets = _selected_offsets(selected)
        self._response_age = self._response_age.masked_fill(selected, 0)
        current_step = frame.steps.max(dim=-1, keepdim=True).values.clamp_min(0)
        self._last_refresh_step = torch.where(selected, current_step.expand_as(generated), self._last_refresh_step)
        self._previous_student_score = scores.detach()
        return selected_offsets

    def _student_for_device(self, device: torch.device) -> StageBRefreshStudentScorer:
        if self._student is None:
            self._student = StageBRefreshStudentScorer.from_pretrained(self._student_checkpoint, device=device)
            return self._student
        current = next(self._student.parameters()).device
        if current != device:
            self._student.to(device)
        return self._student

    def _runtime_features(self, *, block_mask: torch.Tensor, frame: Frame) -> StageBStudentFeatures:
        if self._response_age is None or self._last_refresh_step is None or self._previous_student_score is None:
            raise RuntimeError("Student refresh state must be initialized before feature construction.")
        if self._student is None:
            raise RuntimeError("Student scorer must be loaded before feature construction.")
        generated = frame.generated_tokens
        batch, response_len = generated.shape
        seq_len = max(frame.prompts.size(-1) + response_len, 1)
        offsets = torch.arange(response_len, device=generated.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
        max_token = generated.clamp_min(1).amax(dim=-1, keepdim=True).to(dtype=torch.float32)
        current_step = frame.steps.max(dim=-1, keepdim=True).values.clamp_min(0).to(dtype=torch.float32)
        confidence = _confidence_or_zero(frame, generated)
        uncertainty = torch.where(
            torch.isfinite(confidence),
            1.0 - confidence.clamp(0.0, 1.0),
            torch.ones_like(confidence),
        )
        active_distance = _active_distance(block_mask)
        response_len_f = float(max(response_len, 1))
        base_rows = torch.stack(
            (
                generated.to(dtype=torch.float32) / max_token.clamp_min(1.0),
                self._response_age.to(dtype=torch.float32) / (current_step + 1.0),
                self._last_refresh_step.to(dtype=torch.float32) / (current_step + 1.0),
                (float(frame.prompts.size(-1)) + offsets) / float(seq_len),
                offsets / float(seq_len),
                _block_index(block_mask, self._block_length).to(dtype=torch.float32),
                torch.remainder(offsets, response_len_f) / response_len_f,
                generated.ne(self._mask_token_id).to(dtype=torch.float32),
                generated.eq(self._mask_token_id).to(dtype=torch.float32),
                current_step.expand_as(generated).to(dtype=torch.float32),
                self._previous_student_score.to(dtype=torch.float32),
                self._response_age.to(dtype=torch.float32),
                1.0 / (active_distance + 1.0),
                torch.where(torch.isfinite(confidence), confidence, torch.zeros_like(confidence)),
                uncertainty + active_distance / float(seq_len),
            ),
            dim=-1,
        )
        values = base_rows.unsqueeze(0).expand(len(self._student.layer_indices), -1, -1, -1)
        values = values.reshape(len(self._student.layer_indices), batch * response_len, DEFAULT_FEATURE_DIM)
        layer_indices = torch.tensor(self._student.layer_indices, dtype=torch.long, device=generated.device)
        return StageBStudentFeatures(values=values, layer_indices=layer_indices)


def _confidence_or_zero(frame: Frame, generated: torch.Tensor) -> torch.Tensor:
    if frame.confidence is None:
        return torch.zeros_like(generated, dtype=torch.float32)
    return frame.confidence.to(dtype=torch.float32)


def _active_distance(block_mask: torch.Tensor) -> torch.Tensor:
    batch, response_len = block_mask.shape
    positions = torch.arange(response_len, device=block_mask.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
    fallback = torch.full((batch, 1), response_len, dtype=torch.float32, device=block_mask.device)
    active_positions = torch.where(block_mask, positions, fallback)
    nearest = active_positions.amin(dim=-1, keepdim=True)
    return (positions - nearest).abs()


def _block_index(block_mask: torch.Tensor, block_length: int) -> torch.Tensor:
    batch, response_len = block_mask.shape
    positions = torch.arange(response_len, device=block_mask.device).unsqueeze(0).expand(batch, -1)
    fallback = torch.full((batch, response_len), response_len, dtype=torch.long, device=block_mask.device)
    first_active = torch.where(block_mask, positions, fallback).amin(dim=-1, keepdim=True)
    block = first_active // max(block_length, 1)
    return block.expand(batch, response_len)
