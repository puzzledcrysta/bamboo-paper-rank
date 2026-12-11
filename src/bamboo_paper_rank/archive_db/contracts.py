"""Data contracts and exceptions for archive_db persistence layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "laid_line_spacing_mm",
    "chain_line_pitch_mm",
    "basis_weight_gsm",
    "fiber_length_mm",
    "alkaline_ph",
    "cie_lab_delta_e",
)


class ArchiveDbError(RuntimeError):
    """Base error raised by archive_db operations."""


class OptimisticLockError(ArchiveDbError):
    """Raised when an expected state revision does not match database state."""

    def __init__(self, expected_revision: int, actual_revision: int) -> None:
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(f"Optimistic lock mismatch: expected {expected_revision}, actual {actual_revision}")


class ProfileNotFoundError(ArchiveDbError):
    """Raised when a requested rank profile version or checkpoint does not exist."""


@dataclass(frozen=True)
class RankProfile:
    """Versioned bamboo-paper feature normalization and conservation safety thresholds."""

    profile_version: int
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    feature_offsets: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ph_min: float = 6.5
    ph_max: float = 9.5
    delta_e_cap: float = 12.0
    is_active: bool = True
    revision: int = 1
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("feature_means", "feature_scales", "feature_offsets"):
            d[k] = list(d[k])
        return d


@dataclass(frozen=True)
class RankerCheckpoint:
    """Versioned ranking model weights tied to a pinned normalization profile."""

    checkpoint_id: str
    profile_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    learning_rate: float
    digest: str
    is_active: bool = True
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["weights"] = list(d["weights"])
        return d


@dataclass(frozen=True)
class CommitLogEntry:
    """Idempotent batch commit record stored in query_commit_log."""

    commit_key: str
    batch_id: str
    profile_version: int
    checkpoint_id: str
    expected_revision: int
    status: str
    summary: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantinedLotRecord:
    """Conservation-safety quarantined bamboo paper lot record."""

    batch_id: str
    folio_query_id: str
    mill_lot_id: str
    reason_code: str
    severity: str
    alkaline_ph: float
    cie_lab_delta_e: float
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of an atomic rollback to a historical profile and checkpoint."""

    previous_profile_version: int
    active_profile_version: int
    active_checkpoint_id: str
    revision: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
