"""Contracts for exact fixed-point sufficient-statistic reduction across archive shards."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from bamboo_paper_rank.fiber_norm.contracts import FEATURE_COUNT

FIXED_SCALE: int = 10**12


@dataclass
class QuerySufficientStats:
    """Exact integer-scaled additive sufficient statistics for a single folio_query_id."""

    folio_query_id: str
    active_count: int = 0
    padding_skipped: int = 0
    quarantined_skipped: int = 0
    q_weight_sum: int = 0
    q_wr_sum: int = 0
    q_wrr_sum: int = 0
    q_wy_sum: int = 0
    q_ws_sum: int = 0
    q_wx_sum: list[int] = field(default_factory=lambda: [0] * FEATURE_COUNT)
    q_wrx_sum: list[int] = field(default_factory=lambda: [0] * FEATURE_COUNT)

    def copy(self) -> "QuerySufficientStats":
        return QuerySufficientStats(
            self.folio_query_id, self.active_count, self.padding_skipped, self.quarantined_skipped,
            self.q_weight_sum, self.q_wr_sum, self.q_wrr_sum, self.q_wy_sum, self.q_ws_sum,
            list(self.q_wx_sum), list(self.q_wrx_sum),
        )

    def merge_inplace(self, other: "QuerySufficientStats") -> None:
        self.active_count += other.active_count
        self.padding_skipped += other.padding_skipped
        self.quarantined_skipped += other.quarantined_skipped
        self.q_weight_sum += other.q_weight_sum
        self.q_wr_sum += other.q_wr_sum
        self.q_wrr_sum += other.q_wrr_sum
        self.q_wy_sum += other.q_wy_sum
        self.q_ws_sum += other.q_ws_sum
        for idx in range(FEATURE_COUNT):
            self.q_wx_sum[idx] += other.q_wx_sum[idx]
            self.q_wrx_sum[idx] += other.q_wrx_sum[idx]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShardPartialAccumulator:
    """Associative, commutative partial reduction state for a micro-batch or archive shard."""

    shard_label: str = "global"
    profile_version: int = 1
    total_padding_skipped: int = 0
    total_quarantined_skipped: int = 0
    query_stats: dict[str, QuerySufficientStats] = field(default_factory=dict)

    def merge_inplace(self, other: "ShardPartialAccumulator") -> None:
        if self.profile_version != other.profile_version:
            raise ValueError(
                f"Cannot merge accumulators from different profile versions: {self.profile_version} vs {other.profile_version}"
            )
        self.total_padding_skipped += other.total_padding_skipped
        self.total_quarantined_skipped += other.total_quarantined_skipped
        for qid, qstat in other.query_stats.items():
            if qid not in self.query_stats:
                self.query_stats[qid] = qstat.copy()
            else:
                self.query_stats[qid].merge_inplace(qstat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_label": self.shard_label,
            "profile_version": self.profile_version,
            "total_padding_skipped": self.total_padding_skipped,
            "total_quarantined_skipped": self.total_quarantined_skipped,
            "query_stats": {qid: self.query_stats[qid].to_dict() for qid in sorted(self.query_stats)},
        }


@dataclass(frozen=True)
class ReducedGradientResult:
    """Finalized canonical gradient, loss decomposition, and bit-stable digest."""

    profile_version: int
    query_count: int
    active_count: int
    padding_skipped: int
    quarantined_skipped: int
    total_weight: float
    grad_weights: tuple[float, ...]
    grad_bias: float
    pointwise_loss: float
    pairwise_loss: float
    total_loss: float
    weighted_rmse: float
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["grad_weights"] = list(d["grad_weights"])
        return d
