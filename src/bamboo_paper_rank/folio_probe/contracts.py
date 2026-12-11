"""Data contracts for 5-mode parity fuzzing, rollback isolation, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bamboo_paper_rank.rank_audit.contracts import ParityComparison


@dataclass(frozen=True)
class FiveModeParityReport:
    """Aggregated outcome of single/micro/full/shuffled/sharded parity verification."""

    passed: bool
    reference_digest: str
    active_count: int
    padding_skipped: int
    quarantined_skipped: int
    comparisons: tuple[ParityComparison, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reference_digest": self.reference_digest,
            "active_count": self.active_count,
            "padding_skipped": self.padding_skipped,
            "quarantined_skipped": self.quarantined_skipped,
            "comparisons": [c.to_dict() for c in self.comparisons],
        }


@dataclass(frozen=True)
class RollbackProbeReport:
    """Outcome of stale optimistic-lock, mid-rollback fault, and post-rollback cleanliness checks."""

    passed: bool
    stale_lock_rejected: bool
    failed_rollback_clean: bool
    atomic_rollback_verified: bool
    post_rollback_parity_verified: bool
    stale_checkpoint_rejected: bool
    reason_persisted: bool
    active_profile_after: int
    active_checkpoint_after: str
    final_revision: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MissingWeightsProbeReport:
    """Outcome of safety-review-still-runs-but-unverified-rankings-are-blocked replay."""

    passed: bool
    safety_review_ran: bool
    rankings_not_delivered: bool
    update_blocked: bool
    commit_held: bool
    hold_reasons: tuple[str, ...]
    resolution_reason: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hold_reasons"] = list(self.hold_reasons)
        return d


@dataclass(frozen=True)
class StreamingMemoryReport:
    """O(N) streaming throughput and bounded-memory tracemalloc benchmark metrics."""

    passed: bool
    total_items: int
    total_batches: int
    active_reduced: int
    elapsed_seconds: float
    items_per_sec: float
    peak_kib: float
    retained_kib: float
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_seconds"] = round(self.elapsed_seconds, 6)
        d["items_per_sec"] = round(self.items_per_sec, 2)
        d["peak_kib"] = round(self.peak_kib, 2)
        d["retained_kib"] = round(self.retained_kib, 2)
        return d
