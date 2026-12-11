"""Deterministic multi-archive feature and ranking gradient reducer with 5-mode parity."""

from .contracts import (
    FIXED_SCALE,
    QuerySufficientStats,
    ReducedGradientResult,
    ShardPartialAccumulator,
)
from .service import LaidReduceService

__all__ = [
    "FIXED_SCALE",
    "LaidReduceService",
    "QuerySufficientStats",
    "ReducedGradientResult",
    "ShardPartialAccumulator",
]
