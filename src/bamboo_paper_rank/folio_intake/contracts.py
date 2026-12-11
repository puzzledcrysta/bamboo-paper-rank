"""Data contracts for rare-book bamboo paper candidate intake and micro-batch slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FolioCandidate:
    """Single bamboo-paper material candidate evaluated for a damaged ancient folio leaf."""

    folio_query_id: str
    mill_lot_id: str
    laid_line_spacing_mm: float
    chain_line_pitch_mm: float
    basis_weight_gsm: float
    fiber_length_mm: float
    alkaline_ph: float
    cie_lab_delta_e: float
    expert_match_score: float
    candidate_weight: float = 1.0
    is_padding_cand: bool = False
    eval_ts: float = 0.0
    archive_shard_id: str = "shard-default"

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.folio_query_id, self.mill_lot_id, self.archive_shard_id)

    def raw_feature_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.laid_line_spacing_mm,
            self.chain_line_pitch_mm,
            self.basis_weight_gsm,
            self.fiber_length_mm,
            self.alkaline_ph,
            self.cie_lab_delta_e,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FolioCandidate":
        return cls(
            folio_query_id=str(payload["folio_query_id"]),
            mill_lot_id=str(payload["mill_lot_id"]),
            laid_line_spacing_mm=float(payload["laid_line_spacing_mm"]),
            chain_line_pitch_mm=float(payload["chain_line_pitch_mm"]),
            basis_weight_gsm=float(payload["basis_weight_gsm"]),
            fiber_length_mm=float(payload["fiber_length_mm"]),
            alkaline_ph=float(payload["alkaline_ph"]),
            cie_lab_delta_e=float(payload["cie_lab_delta_e"]),
            expert_match_score=float(payload.get("expert_match_score", 0.0)),
            candidate_weight=float(payload.get("candidate_weight", 1.0)),
            is_padding_cand=bool(payload.get("is_padding_cand", False)),
            eval_ts=float(payload.get("eval_ts", 0.0)),
            archive_shard_id=str(payload.get("archive_shard_id", "shard-default")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FolioMicroBatch:
    """Fixed-size or variable-size candidate micro-batch with explicit padding count."""

    batch_index: int
    archive_shard_id: str
    candidates: tuple[FolioCandidate, ...]
    active_count: int
    padding_count: int


@dataclass(frozen=True)
class ShardSlice:
    """Regional papermaking archive shard partition of candidates."""

    archive_shard_id: str
    candidates: tuple[FolioCandidate, ...]
    active_count: int
    padding_count: int


@dataclass(frozen=True)
class IntakeStats:
    """Summary counts emitted by folio_intake filtering and masking."""

    total_received: int
    accepted_active: int
    padding_masked: int
    future_excluded: int
    invalid_weight_masked: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class IntakeResult:
    """Sanitized candidate stream and accounting stats produced by FolioIntakeService."""

    candidates: tuple[FolioCandidate, ...]
    cutoff_ts: float | None
    stats: IntakeStats
