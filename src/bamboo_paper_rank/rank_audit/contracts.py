"""Data contracts for pre/post ranking audit, NDCG/RMSE metrics, and batch hold decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bamboo_paper_rank.archive_db.contracts import CommitLogEntry


@dataclass(frozen=True)
class AuditPolicy:
    """Thresholds controlling anomalous batch hold during ranking audit."""

    max_score_drift: float = 3.5
    max_raw_grad_norm_ceiling: float = 50.0
    parity_abs_tolerance: float = 1e-9
    ndcg_k: int = 5


@dataclass(frozen=True)
class AuditMetrics:
    """Ranking quality, drift, and alignment metrics computed across folio queries."""

    pre_ndcg_at_k: float
    post_ndcg_at_k: float
    weighted_rmse: float
    pairwise_concordance: float
    max_score_drift: float
    mean_score_drift: float
    top1_flip_rate: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 8) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class ParityComparison:
    """Numerical parity comparison between a candidate execution mode and reference mode."""

    mode_name: str
    passed: bool
    max_grad_abs_diff: float
    max_weight_abs_diff: float
    loss_abs_diff: float
    ranking_exact_match: bool
    digest_exact_match: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    """Reconciliation digest and hold/approve verdict for a PaperRankResult."""

    batch_id: str
    profile_version: int
    reconciliation_digest: str
    metrics: AuditMetrics
    hold_recommended: bool
    hold_reasons: tuple[str, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "profile_version": self.profile_version,
            "reconciliation_digest": self.reconciliation_digest,
            "metrics": self.metrics.to_dict(),
            "hold_recommended": self.hold_recommended,
            "hold_reasons": list(self.hold_reasons),
            "status": self.status,
        }


@dataclass(frozen=True)
class CommitAuditOutcome:
    """Combined audit report and persisted commit log entry."""

    audit: AuditReport
    commit_entry: CommitLogEntry
    was_replayed: bool
    db_revision: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit": self.audit.to_dict(),
            "commit_entry": self.commit_entry.to_dict(),
            "was_replayed": self.was_replayed,
            "db_revision": self.db_revision,
        }
