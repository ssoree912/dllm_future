from __future__ import annotations

from pathlib import Path

from .records import RecordSchemaError
from .runtime_refresh_cache import RefreshCacheConfig
from .runtime_retention_only_cache import RuntimeRetentionOnlyCache


class RuntimeEvictionOnlyCache(RuntimeRetentionOnlyCache):
    def __init__(
        self,
        model_config: RefreshCacheConfig,
        *,
        retention_checkpoint: str | Path,
        eviction_ratio: float | None = None,
        keep_count: int | None = None,
        budget: int = 0,
        full_refresh_period: int = 0,
        prompt_refresh_period: int = 50,
        mask_token_id: int,
        block_length: int,
    ) -> None:
        super().__init__(
            model_config,
            retention_checkpoint=retention_checkpoint,
            retention_ratio=_keep_ratio_from_eviction_ratio(eviction_ratio),
            retention_keep_count=keep_count,
            budget=budget,
            full_refresh_period=full_refresh_period,
            prompt_refresh_period=prompt_refresh_period,
            mask_token_id=mask_token_id,
            block_length=block_length,
        )


def _keep_ratio_from_eviction_ratio(eviction_ratio: float | None) -> float | None:
    if eviction_ratio is None:
        return None
    if not 0.0 <= eviction_ratio < 1.0:
        raise RecordSchemaError("eviction_ratio", "[0, 1)", str(eviction_ratio))
    return 1.0 - eviction_ratio
