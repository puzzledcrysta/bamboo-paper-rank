"""Ranking weight updates, gradient clipping, step decay, and deterministic tie-broken top-K."""

from .contracts import (
    PaperRankResult,
    RankedLotScore,
    RankerConfig,
    WeightUpdateOutcome,
)
from .service import PaperRankerService

__all__ = [
    "PaperRankResult",
    "PaperRankerService",
    "RankedLotScore",
    "RankerConfig",
    "WeightUpdateOutcome",
]
