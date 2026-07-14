from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Protocol

from src.future_utility.runtime_prompt_eviction_cache import (
    PromptEvictionPolicy,
    RuntimePromptEvictionCache,
)

DEFAULT_MASK_TOKEN_ID: Final = 126336


class PromptEvictionModelConfig(Protocol):
    num_attention_heads: int
    num_key_value_heads: int


class PromptEvictionCache(RuntimePromptEvictionCache):
    """Config-facing wrapper (Hydra ``_target_``). Resolves ``mask_token_id`` from the
    model config and, for the ``oracle_needle`` policy, loads the needle marker token ids
    from the dataset ``*.meta.json`` emitted by ``tasks/ruler_niah/gen_niah.py``."""

    def __init__(
        self,
        model_config: PromptEvictionModelConfig,
        *,
        policy: PromptEvictionPolicy = "full",
        keep_ratio: float | None = 0.5,
        keep_count: int | None = None,
        sink_tokens: int = 4,
        needle_window: int = 24,
        marker_meta: str | Path | None = None,
        marker_token_ids: list[int] | None = None,
        mask_token_id: int | None = None,
        block_length: int | None = None,
    ) -> None:
        if marker_token_ids is None and marker_meta:
            marker_token_ids = _load_marker_ids(marker_meta)
        super().__init__(
            model_config,
            policy=policy,
            keep_ratio=keep_ratio,
            keep_count=keep_count,
            sink_tokens=sink_tokens,
            needle_window=needle_window,
            marker_token_ids=marker_token_ids,
            mask_token_id=_mask_token_id(model_config, mask_token_id),
            block_length=block_length,
        )


def _load_marker_ids(marker_meta: str | Path) -> list[int]:
    meta = json.loads(Path(marker_meta).read_text())
    ids = meta.get("marker_token_ids")
    if not ids:
        raise ValueError(f"{marker_meta} has no 'marker_token_ids'")
    return [int(i) for i in ids]


def _mask_token_id(model_config: PromptEvictionModelConfig, override: int | None) -> int:
    if override is not None:
        return override
    return int(getattr(model_config, "mask_token_id", DEFAULT_MASK_TOKEN_ID))
