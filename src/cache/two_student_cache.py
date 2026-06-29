"""Proxy to d2Cache's TwoStudentCache, available when /workspace/dllm/d2Cache/src is on sys.path."""
from __future__ import annotations

import sys
from pathlib import Path

_D2C_SRC = str(Path("/workspace/dllm/d2Cache/src"))


def _load_two_student_module():
    if _D2C_SRC not in sys.path:
        sys.path.insert(0, _D2C_SRC)
    import cache.two_student_cache as module  # type: ignore[import]

    return module


def __getattr__(name: str):
    if name == "TwoStudentCache":
        return _load_two_student_module().TwoStudentCache
    if name == "_add_retention_to_mask":
        return _load_two_student_module()._add_retention_to_mask
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
