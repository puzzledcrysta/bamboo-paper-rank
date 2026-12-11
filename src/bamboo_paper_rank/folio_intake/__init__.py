"""Conservation-query candidate intake, micro-batch slicing, padding mask, and cutoff filtering."""

from .contracts import (
    FolioCandidate,
    FolioMicroBatch,
    IntakeResult,
    IntakeStats,
    ShardSlice,
)
from .service import FolioIntakeService

__all__ = [
    "FolioCandidate",
    "FolioIntakeService",
    "FolioMicroBatch",
    "IntakeResult",
    "IntakeStats",
    "ShardSlice",
]
