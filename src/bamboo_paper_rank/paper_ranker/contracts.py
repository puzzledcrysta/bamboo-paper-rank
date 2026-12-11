"""Data contracts for bamboo-paper ranking updates and deterministic top-K material scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bamboo_paper_rank.archive_db.contracts import QuarantinedLotRecord, RankerCheckpoint
from bamboo_paper_rank.folio_intake.contracts import IntakeStats
from bamboo_paper_rank.grain_gate.contracts import SafetyVerdict
from bamboo_paper_rank.laid_reduce.contracts import ReducedGradientResult


@dataclass(frozen=True)
class RankerConfig:
    """Hyperparameters for gradient clipping, L2 regularization, and step-size decay."""

    base_learning_rate: float = 0.08
    decay_rate: float = 0.15
    min_learning_rate: float = 0.005
    max_grad_norm: float = 2.0
    l2_penalty: float = 1e-4
    pairwise_alpha: float = 0.35
    default_top_k: int = 5


@dataclass(frozen=True)
class RankedLotScore:
    """Single scored bamboo-paper lot candidate with deterministic rank position."""

    folio_query_id: str
    mill_lot_id: str
    archive_shard_id: str
    rank: int
    score: float
    expert_match_score: float
    safety_factor: float
    downweighted: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["score"] = round(self.score, 12)
        return d


@dataclass(frozen=True)
class WeightUpdateOutcome:
    """Pre/post gradient clipping and weight step telemetry."""

    step_index: int
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    previous_weights: tuple[float, ...]
    previous_bias: float
    updated_weights: tuple[float, ...]
    updated_bias: float
    max_weight_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "learning_rate": self.learning_rate,
            "raw_grad_norm": round(self.raw_grad_norm, 12),
            "clipped_grad_norm": round(self.clipped_grad_norm, 12),
            "was_clipped": self.was_clipped,
            "previous_weights": [round(w, 12) for w in self.previous_weights],
            "previous_bias": round(self.previous_bias, 12),
            "updated_weights": [round(w, 12) for w in self.updated_weights],
            "updated_bias": round(self.updated_bias, 12),
            "max_weight_delta": round(self.max_weight_delta, 12),
        }


@dataclass(frozen=True)
class PaperRankResult:
    """Complete output of an end-to-end micro-batch ranking and optional weight update run.

    ``weights_verified`` records whether the effective weights could be proven to belong to the
    pinned profile version. When an old-version checkpoint is missing, the run still performs the
    conservation safety review, but its rankings are never delivered as an old-version ranking and
    are ineligible for commit (``weights_verified=False``, ``resolution_reason`` explains why).
    """

    batch_id: str
    profile_version: int
    base_checkpoint: RankerCheckpoint
    next_checkpoint: RankerCheckpoint | None
    intake_stats: IntakeStats
    safety_verdict: SafetyVerdict
    reduction: ReducedGradientResult
    update_outcome: WeightUpdateOutcome | None
    pre_rankings: dict[str, tuple[RankedLotScore, ...]]
    post_rankings: dict[str, tuple[RankedLotScore, ...]]
    quarantined_records: tuple[QuarantinedLotRecord, ...]
    weights_verified: bool = True
    resolution_reason: str = "PINNED_CHECKPOINT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "profile_version": self.profile_version,
            "base_checkpoint_id": self.base_checkpoint.checkpoint_id,
            "next_checkpoint_id": self.next_checkpoint.checkpoint_id if self.next_checkpoint else None,
            "weights_verified": self.weights_verified,
            "resolution_reason": self.resolution_reason,
            "intake_stats": self.intake_stats.to_dict(),
            "safety_verdict": self.safety_verdict.to_dict(),
            "reduction": self.reduction.to_dict(),
            "update_outcome": self.update_outcome.to_dict() if self.update_outcome else None,
            "pre_rankings": {q: [r.to_dict() for r in rows] for q, rows in self.pre_rankings.items()},
            "post_rankings": {q: [r.to_dict() for r in rows] for q, rows in self.post_rankings.items()},
            "quarantined_count": len(self.quarantined_records),
        }
