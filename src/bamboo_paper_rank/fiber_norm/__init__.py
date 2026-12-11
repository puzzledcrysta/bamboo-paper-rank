"""Shift-invariant feature normalization, scanner dropout isolation, and zero-variance guard."""

from .contracts import (
    DEFAULT_DROPOUT_SENTINELS,
    FEATURE_COUNT,
    NormalizationReport,
    NormalizedCandidate,
    NormConfig,
)
from .service import FiberNormService

__all__ = [
    "DEFAULT_DROPOUT_SENTINELS",
    "FEATURE_COUNT",
    "FiberNormService",
    "NormConfig",
    "NormalizationReport",
    "NormalizedCandidate",
]
