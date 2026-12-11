"""Conservation safety gating for acidic lots, severe color mismatch, and fiber outliers."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from bamboo_paper_rank.archive_db.contracts import QuarantinedLotRecord, RankProfile
from bamboo_paper_rank.fiber_norm.contracts import NormalizedCandidate

from .contracts import (
    GatedCandidate,
    GatePolicy,
    GateReport,
    MadDiagnostic,
    SafetyVerdict,
)

STRUCTURAL_CHANNELS: tuple[int, ...] = (0, 1, 2, 3)


def _median_sorted(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mid = n // 2
    return values[mid] if n % 2 == 1 else 0.5 * (values[mid - 1] + values[mid])


class GrainGateService:
    """Evaluates bamboo-paper safety rules deterministically without batch-order dependence."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self._policy = policy or GatePolicy()

    @property
    def policy(self) -> GatePolicy:
        return self._policy

    def evaluate_candidate(
        self,
        item: NormalizedCandidate,
        profile: RankProfile,
    ) -> GatedCandidate:
        """Apply pinned-profile safety quarantine and fiber-mismatch down-weighting to one candidate."""
        if item.is_padding or item.effective_weight <= 0.0:
            return GatedCandidate(item, 0.0, 0.0, False, False, "PADDING_SLOT", "NONE")

        cand = item.candidate
        if len(item.dropout_channels) >= self._policy.max_dropout_channels:
            return GatedCandidate(item, 0.0, 0.0, True, False, "SCANNER_DROPOUT_EXCESSIVE", "HIGH")

        if (
            "alkaline_ph" not in item.dropout_channels
            and math.isfinite(cand.alkaline_ph)
            and (cand.alkaline_ph < profile.ph_min or cand.alkaline_ph > profile.ph_max)
        ):
            return GatedCandidate(item, 0.0, 0.0, True, False, "ACIDIC_OR_ALKALINE_OUT_OF_RANGE", "CRITICAL")

        if (
            "cie_lab_delta_e" not in item.dropout_channels
            and math.isfinite(cand.cie_lab_delta_e)
            and (cand.cie_lab_delta_e < 0.0 or cand.cie_lab_delta_e > profile.delta_e_cap)
        ):
            return GatedCandidate(item, 0.0, 0.0, True, False, "COLOR_DELTA_E_EXCEEDED", "HIGH")

        max_struct_z = max(abs(item.features[idx]) for idx in STRUCTURAL_CHANNELS)
        if max_struct_z > self._policy.fiber_z_hard_limit:
            return GatedCandidate(item, 0.0, 0.0, True, False, "FIBER_STRUCTURE_EXTREME_OUTLIER", "HIGH")

        if max_struct_z > self._policy.fiber_z_soft_limit:
            excess = max_struct_z - self._policy.fiber_z_soft_limit
            factor = max(self._policy.min_downweight_factor, round(1.0 / (1.0 + 0.65 * excess), 8))
            return GatedCandidate(
                item, item.effective_weight * factor, factor, False, True, "FIBER_MISMATCH_DOWNWEIGHTED", "WARN"
            )

        return GatedCandidate(item, item.effective_weight, 1.0, False, False, "OK", "NONE")

    def evaluate_batch(
        self,
        items: Iterable[NormalizedCandidate],
        profile: RankProfile,
        batch_id: str = "batch-default",
    ) -> GateReport:
        """Gate a batch of normalized candidates and produce a conservation safety verdict."""
        gated_items: list[GatedCandidate] = []
        quarantined_records: list[QuarantinedLotRecord] = []
        safe_active = quarantined_count = downweighted_count = 0

        for item in items:
            gated = self.evaluate_candidate(item, profile)
            gated_items.append(gated)
            if item.is_padding:
                continue
            if gated.quarantined:
                quarantined_count += 1
                c = item.candidate
                quarantined_records.append(
                    QuarantinedLotRecord(
                        batch_id, c.folio_query_id, c.mill_lot_id, gated.reason_code, gated.severity,
                        float(c.alkaline_ph) if math.isfinite(c.alkaline_ph) else -1.0,
                        float(c.cie_lab_delta_e) if math.isfinite(c.cie_lab_delta_e) else -1.0,
                    )
                )
            else:
                safe_active += 1
                if gated.downweighted:
                    downweighted_count += 1

        quarantined_records.sort(key=lambda r: (r.folio_query_id, r.mill_lot_id, r.reason_code))
        total_non_pad = safe_active + quarantined_count
        q_ratio = (quarantined_count / total_non_pad) if total_non_pad > 0 else 0.0
        verdict = self.arbitrate_safety(
            safe_active_count=safe_active,
            quarantined_count=quarantined_count,
            downweighted_count=downweighted_count,
            quarantine_ratio=q_ratio,
        )
        return GateReport(tuple(gated_items), tuple(quarantined_records), verdict)

    def arbitrate_safety(
        self,
        *,
        safe_active_count: int,
        quarantined_count: int,
        downweighted_count: int,
        quarantine_ratio: float,
    ) -> SafetyVerdict:
        """Decide whether a batch should be held due to excessive unsafe bamboo-paper lots."""
        if safe_active_count == 0 and quarantined_count > 0:
            return SafetyVerdict(
                True, 1.0, 0, quarantined_count, downweighted_count,
                "HOLD_NO_SAFE_CANDIDATES",
                "All non-padding bamboo paper lots were quarantined by conservation safety rules.",
            )
        if quarantine_ratio > self._policy.max_quarantine_ratio:
            return SafetyVerdict(
                True, round(quarantine_ratio, 6), safe_active_count, quarantined_count, downweighted_count,
                "HOLD_CONSERVATION_RISK",
                f"Quarantined ratio {quarantine_ratio:.2%} exceeds ceiling {self._policy.max_quarantine_ratio:.2%}.",
            )
        return SafetyVerdict(
            False, round(quarantine_ratio, 6), safe_active_count, quarantined_count, downweighted_count,
            "PASS", "Conservation safety thresholds satisfied.",
        )

    def diagnose_mad_outliers(self, items: Sequence[NormalizedCandidate]) -> MadDiagnostic:
        """Compute order-invariant per-channel MAD outlier telemetry over non-padding candidates."""
        active = sorted(
            (it for it in items if not it.is_padding and it.effective_weight > 0.0),
            key=lambda it: it.candidate.canonical_key(),
        )
        if not active:
            zeros = (0.0,) * len(STRUCTURAL_CHANNELS)
            return MadDiagnostic(zeros, zeros, ())

        medians: list[float] = []
        mads: list[float] = []
        for idx in STRUCTURAL_CHANNELS:
            col = sorted(it.features[idx] for it in active)
            med = _median_sorted(col)
            medians.append(med)
            mads.append(_median_sorted(sorted(abs(v - med) for v in col)))

        flagged: set[str] = set()
        for it in active:
            for pos, idx in enumerate(STRUCTURAL_CHANNELS):
                if mads[pos] > 1e-9 and 0.67448975 * abs(it.features[idx] - medians[pos]) / mads[pos] > self._policy.mad_outlier_limit:
                    flagged.add(it.candidate.mill_lot_id)
                    break

        return MadDiagnostic(tuple(medians), tuple(mads), tuple(sorted(flagged)))
