from __future__ import annotations

from pathlib import Path
from typing import Final, Protocol

from src.future_utility.runtime_eviction_only_cache import RuntimeEvictionOnlyCache

DEFAULT_MASK_TOKEN_ID: Final = 126336


class EvictionOnlyModelConfig(Protocol):
    num_attention_heads: int
    num_key_value_heads: int


class EvictionOnlyCache(RuntimeEvictionOnlyCache):
    def __init__(
        self,
        model_config: EvictionOnlyModelConfig,
        *,
        retention_checkpoint: str | Path,
        future_utility_src: str | Path | None = None,
        eviction_ratio: float | None = None,
        keep_count: int | None = None,
        budget: int = 0,
        full_refresh_period: int = 0,
        prompt_refresh_period: int = 50,
        block_length: int = 32,
        mask_token_id: int | None = None,
    ) -> None:
        del future_utility_src
        super().__init__(
            model_config,
            retention_checkpoint=retention_checkpoint,
            eviction_ratio=eviction_ratio,
            keep_count=keep_count,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=_mask_token_id(model_config, mask_token_id),
            block_length=block_length,
        )


def _mask_token_id(model_config: EvictionOnlyModelConfig, override: int | None) -> int:
    if override is not None:
        return override
    return int(getattr(model_config, "mask_token_id", DEFAULT_MASK_TOKEN_ID))
