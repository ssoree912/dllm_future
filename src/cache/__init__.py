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
    "BlockdCache",
]


def __getattr__(name: str) -> type[dCache]:
    match name:
        case "BlockdCache":
            from .blockd_cache import BlockdCache

            return BlockdCache
        case "dLLMCache":
            from .dllm_cache import dLLMCache

            return dLLMCache
        case "PrefixCache":
            from .prefix_cache import PrefixCache

            return PrefixCache
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
