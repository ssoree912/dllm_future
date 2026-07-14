from .base import (
    AttentionContext,
    CacheState,
    FFNContext,
    ModelForwardContext,
    StaticdCacheLayer,
    dCache,
)

__all__ = [
    "AttentionContext",
    "CacheState",
    "FFNContext",
    "ModelForwardContext",
    "StaticdCacheLayer",
    "dCache",
    "PrefixCache",
    "dLLMCache",
    "d2Cache",
    "BlockdCache",
    "EvictRefreshCache",
    "EvictionOnlyCache",
    "HiddenEvictionOnlyCache",
    "PromptEvictionCache",
    "RetentionOnlyCache",
]


def __getattr__(name: str) -> type[dCache]:
    match name:
        case "BlockdCache":
            from .blockd_cache import BlockdCache

            return BlockdCache
        case "dLLMCache":
            from .dllm_cache import dLLMCache

            return dLLMCache
        case "d2Cache":
            from .d2cache import d2Cache

            return d2Cache
        case "EvictionOnlyCache":
            from .eviction_only_cache import EvictionOnlyCache

            return EvictionOnlyCache
        case "EvictRefreshCache":
            from .evict_refresh_cache import EvictRefreshCache

            return EvictRefreshCache
        case "HiddenEvictionOnlyCache":
            from .hidden_eviction_only_cache import HiddenEvictionOnlyCache

            return HiddenEvictionOnlyCache
        case "PrefixCache":
            from .prefix_cache import PrefixCache

            return PrefixCache
        case "PromptEvictionCache":
            from .prompt_eviction_cache import PromptEvictionCache

            return PromptEvictionCache
        case "RetentionOnlyCache":
            from .retention_only_cache import RetentionOnlyCache

            return RetentionOnlyCache
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
