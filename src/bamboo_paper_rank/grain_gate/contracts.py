"""Data contracts for conservation safety gating and outlier arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bamboo_paper_rank.archive_db.contracts import QuarantinedLotRecord
from bamboo_paper_rank.fiber_norm.contracts import NormalizedCandidate


@dataclass(frozen=True)
class GatePolicy:
    """Thresholds governing rare-book bamboo paper safety quarantine and down-weighting."""

    max_dropout_channels: int = 3
    fiber_z_soft_limit: float = 3.5
    fiber_z_hard_limit: float = 9.0
    min_downweight_factor: float = 0.2
    max_quarantine_ratio: float = 0.60
    mad_outlier_limit: float = 4.0


@dataclass(frozen=True)
class GatedCandidate:
    """Candidate annotated with conservation safety factor and quarantine reason."""

    normalized: NormalizedCandidate
    gated_weight: float
    safety_factor: float
    quarantined: bool
    downweighted: bool
    reason_code: str
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "folio_query_id": self.normalized.candidate.folio_query_id,
            "mill_lot_id": self.normalized.candidate.mill_lot_id,
            "gated_weight": self.gated_weight,
            "safety_factor": self.safety_factor,
            "quarantined": self.quarantined,
            "downweighted": self.downweighted,
            "reason_code": self.reason_code,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class MadDiagnostic:
    """Order-invariant MAD diagnostic summary across active candidates."""

    channel_medians: tuple[float, ...]
    channel_mads: tuple[float, ...]
    flagged_lot_ids: tuple[str, ...]


@dataclass(frozen=True)
class SafetyVerdict:
    """Batch-level conservation safety arbitration decision."""

    hold_batch: bool
    quarantine_ratio: float
    safe_active_count: int
    quarantined_count: int
    downweighted_count: int
    verdict_code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_batch": self.hold_batch,
            "quarantine_ratio": self.quarantine_ratio,
            "safe_active_count": self.safe_active_count,
            "quarantined_count": self.quarantined_count,
            "downweighted_count": self.downweighted_count,
            "verdict_code": self.verdict_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class GateReport:
    """Output of GrainGateService containing gated items, quarantine records, and safety verdict."""

    items: tuple[GatedCandidate, ...]
    quarantined_records: tuple[QuarantinedLotRecord, ...]
    verdict: SafetyVerdict
