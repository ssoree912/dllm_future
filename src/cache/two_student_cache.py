from __future__ import annotations

from pathlib import Path
from typing import Final, Protocol

from src.future_utility.runtime_two_student_cache import RuntimeTwoStudentCache, _add_retention_to_mask

DEFAULT_MASK_TOKEN_ID: Final = 126336


class TwoStudentModelConfig(Protocol):
    num_attention_heads: int
    num_key_value_heads: int


class TwoStudentCache(RuntimeTwoStudentCache):
    def __init__(
        self,
        model_config: TwoStudentModelConfig,
        *,
        retention_checkpoint: str | Path,
        student_checkpoint: str | Path,
        future_utility_src: str | Path | None = None,
        retention_ratio: float | None = None,
        retention_keep_count: int | None = None,
        budget: int = 4,
        full_refresh_period: int = 16,
        prompt_refresh_period: int = 50,
        block_length: int = 32,
        mask_token_id: int | None = None,
    ) -> None:
        del future_utility_src
        super().__init__(
            model_config,
            retention_checkpoint=retention_checkpoint,
            student_checkpoint=student_checkpoint,
            retention_ratio=retention_ratio,
            retention_keep_count=retention_keep_count,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=_mask_token_id(model_config, mask_token_id),
            block_length=block_length,
        )


def _mask_token_id(model_config: TwoStudentModelConfig, override: int | None) -> int:
    if override is not None:
        return override
    return int(getattr(model_config, "mask_token_id", DEFAULT_MASK_TOKEN_ID))
