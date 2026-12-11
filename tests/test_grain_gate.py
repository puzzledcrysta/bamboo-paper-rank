"""Unit tests for grain_gate acidic/color quarantine, down-weighting, and safety arbitration."""

from __future__ import annotations

import unittest

from bamboo_paper_rank.archive_db import build_default_profile
from bamboo_paper_rank.fiber_norm import FiberNormService
from bamboo_paper_rank.folio_intake import FolioCandidate
from bamboo_paper_rank.grain_gate import GatePolicy, GrainGateService


def _mk(
    lot: str,
    *,
    laid: float = 1.45,
    chain: float = 26.5,
    gsm: float = 24.0,
    fiber: float = 2.15,
    ph: float = 7.8,
    delta_e: float = 2.5,
    weight: float = 1.0,
    is_pad: bool = False,
) -> FolioCandidate:
    return FolioCandidate(
        folio_query_id="FOLIO-GATE-01",
        mill_lot_id=lot,
        laid_line_spacing_mm=laid,
        chain_line_pitch_mm=chain,
        basis_weight_gsm=gsm,
        fiber_length_mm=fiber,
        alkaline_ph=ph,
        cie_lab_delta_e=delta_e,
        expert_match_score=7.5,
        candidate_weight=weight,
        is_padding_cand=is_pad,
    )


class TestGrainGate(unittest.TestCase):
    def test_acidic_and_color_outlier_quarantine(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService()
        items = [
            _mk("LOT-GOOD"),
            _mk("LOT-ACIDIC", ph=5.4),
            _mk("LOT-COLOR-BAD", delta_e=15.5),
        ]
        norm_rep = norm.normalize_batch(items, profile=profile)
        gate_rep = gate.evaluate_batch(norm_rep.items, profile=profile, batch_id="b-gate")
        by_lot = {g.normalized.candidate.mill_lot_id: g for g in gate_rep.items}

        self.assertFalse(by_lot["LOT-GOOD"].quarantined)
        self.assertEqual(by_lot["LOT-GOOD"].safety_factor, 1.0)
        self.assertTrue(by_lot["LOT-ACIDIC"].quarantined)
        self.assertEqual(by_lot["LOT-ACIDIC"].gated_weight, 0.0)
        self.assertEqual(by_lot["LOT-ACIDIC"].reason_code, "ACIDIC_OR_ALKALINE_OUT_OF_RANGE")
        self.assertTrue(by_lot["LOT-COLOR-BAD"].quarantined)
        self.assertEqual(by_lot["LOT-COLOR-BAD"].reason_code, "COLOR_DELTA_E_EXCEEDED")
        self.assertEqual(len(gate_rep.quarantined_records), 2)

    def test_fiber_mismatch_soft_downweight_and_hard_quarantine(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService()
        # laid_line mean=1.45, scale=0.35 -> z=5.0 at 3.20 (soft downweight); z=11.0 at 5.30 (hard quarantine)
        items = [_mk("LOT-SOFT", laid=3.20), _mk("LOT-HARD", laid=5.30)]
        norm_rep = norm.normalize_batch(items, profile=profile)
        gate_rep = gate.evaluate_batch(norm_rep.items, profile=profile)
        by_lot = {g.normalized.candidate.mill_lot_id: g for g in gate_rep.items}

        self.assertFalse(by_lot["LOT-SOFT"].quarantined)
        self.assertTrue(by_lot["LOT-SOFT"].downweighted)
        self.assertGreater(by_lot["LOT-SOFT"].safety_factor, 0.2)
        self.assertLess(by_lot["LOT-SOFT"].safety_factor, 1.0)
        self.assertTrue(by_lot["LOT-HARD"].quarantined)
        self.assertEqual(by_lot["LOT-HARD"].reason_code, "FIBER_STRUCTURE_EXTREME_OUTLIER")

    def test_excessive_scanner_dropout_quarantined(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService(GatePolicy(max_dropout_channels=3))
        bad = _mk("LOT-DROP", laid=-999.0, chain=-9999.0, gsm=float("nan"))
        norm_rep = norm.normalize_batch([bad], profile=profile)
        gated = gate.evaluate_candidate(norm_rep.items[0], profile)
        self.assertTrue(gated.quarantined)
        self.assertEqual(gated.reason_code, "SCANNER_DROPOUT_EXCESSIVE")

    def test_conservation_hold_when_quarantine_ratio_exceeds_limit(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService(GatePolicy(max_quarantine_ratio=0.5))
        items = [_mk("L1"), _mk("L2", ph=5.0), _mk("L3", ph=4.8)]
        norm_rep = norm.normalize_batch(items, profile=profile)
        gate_rep = gate.evaluate_batch(norm_rep.items, profile=profile)
        self.assertTrue(gate_rep.verdict.hold_batch)
        self.assertEqual(gate_rep.verdict.verdict_code, "HOLD_CONSERVATION_RISK")

    def test_padding_slot_not_counted_as_quarantine(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService()
        items = [_mk("L1"), _mk("PAD1", ph=2.0, weight=0.0, is_pad=True)]
        norm_rep = norm.normalize_batch(items, profile=profile)
        gate_rep = gate.evaluate_batch(norm_rep.items, profile=profile)
        self.assertFalse(gate_rep.verdict.hold_batch)
        self.assertEqual(gate_rep.verdict.quarantined_count, 0)
        self.assertEqual(gate_rep.verdict.safe_active_count, 1)

    def test_mad_diagnostic_order_invariant(self) -> None:
        profile = build_default_profile()
        norm = FiberNormService()
        gate = GrainGateService()
        items = [
            _mk("L1", gsm=23.5),
            _mk("L2", gsm=24.0),
            _mk("L3", gsm=24.2),
            _mk("L4", gsm=23.8),
            _mk("L5", gsm=24.1),
            _mk("L_OUT", gsm=42.0),
        ]
        rep_a = norm.normalize_batch(items, profile=profile)
        rep_b = norm.normalize_batch(list(reversed(items)), profile=profile)
        diag_a = gate.diagnose_mad_outliers(rep_a.items)
        diag_b = gate.diagnose_mad_outliers(rep_b.items)
        self.assertEqual(diag_a, diag_b)
        self.assertIn("L_OUT", diag_a.flagged_lot_ids)


if __name__ == "__main__":
    unittest.main()
