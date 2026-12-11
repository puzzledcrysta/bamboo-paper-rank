"""Unit tests for fiber_norm shift-invariant centering, dropout isolation, and zero-var guard."""

from __future__ import annotations

import math
import unittest

from bamboo_paper_rank.archive_db import ArchiveDbService, RankProfile
from bamboo_paper_rank.fiber_norm import FiberNormService
from bamboo_paper_rank.folio_intake import FolioCandidate


def _cand(
    lot: str,
    *,
    laid: float = 1.4,
    chain: float = 26.0,
    gsm: float = 24.0,
    fiber: float = 2.1,
    ph: float = 7.8,
    delta_e: float = 2.5,
    weight: float = 1.0,
    is_pad: bool = False,
) -> FolioCandidate:
    return FolioCandidate(
        folio_query_id="FOLIO-NORM-01",
        mill_lot_id=lot,
        laid_line_spacing_mm=laid,
        chain_line_pitch_mm=chain,
        basis_weight_gsm=gsm,
        fiber_length_mm=fiber,
        alkaline_ph=ph,
        cie_lab_delta_e=delta_e,
        expert_match_score=7.0,
        candidate_weight=weight,
        is_padding_cand=is_pad,
    )


class TestFiberNorm(unittest.TestCase):
    def test_large_offset_shift_invariant_centering(self) -> None:
        norm = FiberNormService()
        base_cands = [
            _cand("L1", gsm=20.0, delta_e=1.5),
            _cand("L2", gsm=24.0, delta_e=3.0),
            _cand("L3", gsm=28.0, delta_e=4.5),
            _cand("L4", gsm=32.0, delta_e=6.0),
        ]
        shift = 1e9
        shifted_cands = [
            _cand("L1", gsm=20.0 + shift, delta_e=1.5 + shift),
            _cand("L2", gsm=24.0 + shift, delta_e=3.0 + shift),
            _cand("L3", gsm=28.0 + shift, delta_e=4.5 + shift),
            _cand("L4", gsm=32.0 + shift, delta_e=6.0 + shift),
        ]

        m_base, s_base, o_base = norm.calibrate_profile_stats(base_cands)
        m_shift, s_shift, o_shift = norm.calibrate_profile_stats(shifted_cands)

        self.assertAlmostEqual(s_base[2], s_shift[2], places=6)
        self.assertAlmostEqual(s_base[5], s_shift[5], places=6)

        p_base = RankProfile(1, m_base, s_base, o_base)
        p_shift = RankProfile(1, m_shift, s_shift, o_shift)
        rep_base = norm.normalize_batch(base_cands, profile=p_base)
        rep_shift = norm.normalize_batch(shifted_cands, profile=p_shift)

        for a, b in zip(rep_base.items, rep_shift.items):
            for ch in (2, 5):
                self.assertAlmostEqual(a.features[ch], b.features[ch], places=6)

    def test_zero_variance_and_scanner_dropout_guard(self) -> None:
        norm = FiberNormService()
        # Channel 0 (laid_line) has zero variance; channel 3 has NaN; channel 5 has -999 sentinel
        profile = RankProfile(
            profile_version=1,
            feature_means=(1.4, 26.0, 24.0, 2.1, 7.8, 3.0),
            feature_scales=(0.0, 5.0, 6.0, 0.4, 0.5, 2.0),
        )
        c = _cand("L_BAD", laid=1.4, fiber=float("nan"), delta_e=-999.0)
        res = norm.normalize_candidate(c, profile)
        self.assertEqual(res.features[0], 0.0)
        self.assertEqual(res.features[3], 0.0)
        self.assertEqual(res.features[5], 0.0)
        self.assertIn("laid_line_spacing_mm", res.zero_var_channels)
        self.assertIn("fiber_length_mm", res.dropout_channels)
        self.assertIn("cie_lab_delta_e", res.dropout_channels)
        self.assertTrue(all(math.isfinite(v) for v in res.features))

    def test_padding_candidate_produces_exact_zeros(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            norm = FiberNormService(archive_db=db)
            pad = _cand("L_PAD", laid=99.0, gsm=500.0, weight=0.0, is_pad=True)
            rep = norm.normalize_batch([pad])
            self.assertEqual(rep.padding_count, 1)
            self.assertEqual(rep.active_count, 0)
            self.assertEqual(rep.items[0].features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertEqual(rep.items[0].effective_weight, 0.0)
        finally:
            db.close()

    def test_profile_version_pinning_against_archive_db(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            norm = FiberNormService(archive_db=db)
            db.publish_profile_version(
                feature_means=(2.0, 30.0, 30.0, 2.5, 8.0, 4.0),
                feature_scales=(0.5, 5.0, 5.0, 0.5, 0.5, 2.0),
                expected_revision=1,
            )
            c = _cand("L_PIN")
            r_v1 = norm.normalize_batch([c], profile_version=1)
            r_v2 = norm.normalize_batch([c], profile_version=2)
            self.assertEqual(r_v1.profile_version, 1)
            self.assertEqual(r_v2.profile_version, 2)
            self.assertNotEqual(r_v1.items[0].features, r_v2.items[0].features)
        finally:
            db.close()

    def test_calibration_invariant_to_input_order_and_padding(self) -> None:
        norm = FiberNormService()
        cands = [_cand("L1", gsm=18.0), _cand("L2", gsm=25.0), _cand("L3", gsm=31.0)]
        reordered = [cands[2], _cand("PAD", gsm=999.0, weight=0.0, is_pad=True), cands[0], cands[1]]
        m1, s1, _ = norm.calibrate_profile_stats(cands)
        m2, s2, _ = norm.calibrate_profile_stats(reordered)
        for a, b in zip(m1, m2):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(s1, s2):
            self.assertAlmostEqual(a, b, places=12)

    def test_infinite_feature_isolated_as_dropout(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            norm = FiberNormService(archive_db=db)
            c = _cand("L_INF", chain=float("inf"), ph=99999.0)
            rep = norm.normalize_batch([c])
            self.assertEqual(rep.dropout_candidate_count, 1)
            self.assertEqual(rep.dropout_channel_events, 2)
            self.assertEqual(rep.items[0].features[1], 0.0)
            self.assertEqual(rep.items[0].features[4], 0.0)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
