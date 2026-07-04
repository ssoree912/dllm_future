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
    "EvictionOnlyCache",
    "HiddenEvictionOnlyCache",
    "RetentionOnlyCache",
    "RefreshValueStudentCache",
    "TwoStudentCache",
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
        case "HiddenEvictionOnlyCache":
            from .hidden_eviction_only_cache import HiddenEvictionOnlyCache

            return HiddenEvictionOnlyCache
        case "PrefixCache":
            from .prefix_cache import PrefixCache

            return PrefixCache
        case "RefreshValueStudentCache":
            from .refresh_value_student import RefreshValueStudentCache

            return RefreshValueStudentCache
        case "RetentionOnlyCache":
            from .retention_only_cache import RetentionOnlyCache

            return RetentionOnlyCache
        case "TwoStudentCache":
            from .two_student_cache import TwoStudentCache

            return TwoStudentCache
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
