"""Contracts for bamboo-paper optical and fiber feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bamboo_paper_rank.folio_intake.contracts import FolioCandidate

FEATURE_COUNT = 6
DEFAULT_DROPOUT_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, 99999.0})


@dataclass(frozen=True)
class NormConfig:
    """Configuration controlling zero-variance floors and scanner dropout sentinel detection."""

    variance_floor: float = 1e-9
    clip_normalized_abs: float = 20.0
    dropout_sentinels: frozenset[float] = DEFAULT_DROPOUT_SENTINELS


@dataclass(frozen=True)
class NormalizedCandidate:
    """Normalized bamboo-paper candidate pinned to a specific rank_profile version."""

    candidate: FolioCandidate
    profile_version: int
    features: tuple[float, float, float, float, float, float]
    effective_weight: float
    dropout_channels: tuple[str, ...]
    zero_var_channels: tuple[str, ...]
    is_padding: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "folio_query_id": self.candidate.folio_query_id,
            "mill_lot_id": self.candidate.mill_lot_id,
            "archive_shard_id": self.candidate.archive_shard_id,
            "profile_version": self.profile_version,
            "features": list(self.features),
            "effective_weight": self.effective_weight,
            "dropout_channels": list(self.dropout_channels),
            "zero_var_channels": list(self.zero_var_channels),
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class NormalizationReport:
    """Batch normalization result with pinned profile metadata and anomaly counts."""

    profile_version: int
    items: tuple[NormalizedCandidate, ...]
    active_count: int
    padding_count: int
    dropout_candidate_count: int
    dropout_channel_events: int
    zero_var_channel_hits: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_version": self.profile_version,
            "active_count": self.active_count,
            "padding_count": self.padding_count,
            "dropout_candidate_count": self.dropout_candidate_count,
            "dropout_channel_events": self.dropout_channel_events,
            "zero_var_channel_hits": self.zero_var_channel_hits,
        }
