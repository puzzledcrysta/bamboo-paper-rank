"""Unit tests for paper_ranker gradient clipping, step decay, and tie-broken top-K scoring."""

from __future__ import annotations

import math
import unittest

from bamboo_paper_rank.archive_db import ArchiveDbService
from bamboo_paper_rank.folio_intake import FolioCandidate
from bamboo_paper_rank.folio_probe import generate_conservation_dataset
from bamboo_paper_rank.paper_ranker import PaperRankerService, RankerConfig


def _tie_cand(lot: str, shard: str = "shard-fuyang") -> FolioCandidate:
    return FolioCandidate(
        folio_query_id="FOLIO-TIE-01",
        mill_lot_id=lot,
        laid_line_spacing_mm=1.45,
        chain_line_pitch_mm=26.5,
        basis_weight_gsm=24.0,
        fiber_length_mm=2.15,
        alkaline_ph=7.8,
        cie_lab_delta_e=3.2,
        expert_match_score=7.0,
        candidate_weight=1.0,
        eval_ts=1000.0,
        archive_shard_id=shard,
    )


class TestPaperRanker(unittest.TestCase):
    def test_gradient_clipping_and_deterministic_tie_break(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db, config=RankerConfig(max_grad_norm=1.5))
            cw, cb, raw_n, clip_n, was_clipped = ranker.clip_gradients((10.0, -8.0, 0.0, 0.0, 0.0, 0.0), 4.0)
            self.assertTrue(was_clipped)
            self.assertGreater(raw_n, 1.5)
            self.assertAlmostEqual(clip_n, 1.5, places=10)
            norm_after = math.sqrt(sum(g * g for g in cw) + cb * cb)
            self.assertAlmostEqual(norm_after, 1.5, places=10)

            tied_a = [_tie_cand("LOT-C"), _tie_cand("LOT-A"), _tie_cand("LOT-B")]
            tied_b = [_tie_cand("LOT-B"), _tie_cand("LOT-C"), _tie_cand("LOT-A")]
            res_a = ranker.run_batch(batch_id="t-a", raw_candidates=tied_a, apply_update=False)
            res_b = ranker.run_batch(batch_id="t-b", raw_candidates=tied_b, apply_update=False)
            order_a = [r.mill_lot_id for r in res_a.post_rankings["FOLIO-TIE-01"]]
            order_b = [r.mill_lot_id for r in res_b.post_rankings["FOLIO-TIE-01"]]
            self.assertEqual(order_a, ["LOT-A", "LOT-B", "LOT-C"])
            self.assertEqual(order_b, order_a)
        finally:
            db.close()

    def test_step_size_decay_monotonic_and_bounded(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cfg = RankerConfig(base_learning_rate=0.1, decay_rate=0.25, min_learning_rate=0.01)
            ranker = PaperRankerService(archive_db=db, config=cfg)
            lr0 = ranker.compute_step_size(0)
            lr5 = ranker.compute_step_size(5)
            lr5000 = ranker.compute_step_size(5000)
            self.assertAlmostEqual(lr0, 0.1, places=10)
            self.assertLess(lr5, lr0)
            self.assertEqual(lr5000, 0.01)
        finally:
            db.close()

    def test_weight_update_reduces_loss_on_conservation_batch(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=4, lots_per_query=6, seed=31)
            ranker = PaperRankerService(archive_db=db)
            res1 = ranker.run_batch(batch_id="step-1", raw_candidates=cands, cutoff_ts=cutoff_ts, apply_update=True)
            self.assertIsNotNone(res1.next_checkpoint)
            self.assertIsNotNone(res1.update_outcome)
            res2 = ranker.run_batch(
                batch_id="step-2",
                raw_candidates=cands,
                cutoff_ts=cutoff_ts,
                base_checkpoint=res1.next_checkpoint,
                apply_update=False,
            )
            self.assertLessEqual(res2.reduction.total_loss, res1.reduction.total_loss + 1e-6)
        finally:
            db.close()

    def test_quarantined_lots_excluded_from_top_k(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            good = _tie_cand("LOT-SAFE")
            acidic = FolioCandidate(
                folio_query_id="FOLIO-TIE-01",
                mill_lot_id="LOT-ACID",
                laid_line_spacing_mm=1.45,
                chain_line_pitch_mm=26.5,
                basis_weight_gsm=24.0,
                fiber_length_mm=2.15,
                alkaline_ph=4.5,
                cie_lab_delta_e=0.5,
                expert_match_score=10.0,
                candidate_weight=1.0,
                eval_ts=1000.0,
            )
            res = ranker.run_batch(batch_id="q-excl", raw_candidates=[good, acidic], apply_update=False)
            ranked_ids = [r.mill_lot_id for r in res.post_rankings["FOLIO-TIE-01"]]
            self.assertEqual(ranked_ids, ["LOT-SAFE"])
            self.assertEqual(len(res.quarantined_records), 1)
        finally:
            db.close()

    def test_held_batch_skips_weight_update(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            acidic_only = [
                FolioCandidate(
                    folio_query_id="FOLIO-H1",
                    mill_lot_id=f"LOT-A{i}",
                    laid_line_spacing_mm=1.4,
                    chain_line_pitch_mm=26.0,
                    basis_weight_gsm=24.0,
                    fiber_length_mm=2.1,
                    alkaline_ph=4.2,
                    cie_lab_delta_e=2.0,
                    expert_match_score=6.0,
                )
                for i in range(3)
            ]
            res = ranker.run_batch(batch_id="hold-batch", raw_candidates=acidic_only, apply_update=True)
            self.assertTrue(res.safety_verdict.hold_batch)
            self.assertIsNone(res.next_checkpoint)
            self.assertIsNone(res.update_outcome)
        finally:
            db.close()

    def test_top_k_limit_and_serialization(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=2, lots_per_query=8, seed=44)
            ranker = PaperRankerService(archive_db=db)
            res = ranker.run_batch(
                batch_id="topk-test",
                raw_candidates=cands,
                cutoff_ts=cutoff_ts,
                apply_update=False,
                top_k=3,
            )
            for rows in res.post_rankings.values():
                self.assertLessEqual(len(rows), 3)
            payload = res.to_dict()
            self.assertEqual(payload["batch_id"], "topk-test")
            self.assertIn("reduction", payload)
        finally:
            db.close()

    def test_missing_pinned_checkpoint_keeps_safety_review_but_blocks_update(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=3, lots_per_query=5, seed=61)
            ranker = PaperRankerService(archive_db=db)
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            db._conn.execute("DELETE FROM ranker_checkpoints WHERE profile_version = 1")

            res = ranker.run_batch(
                batch_id="missing-ckpt",
                raw_candidates=cands,
                cutoff_ts=cutoff_ts,
                profile_version=1,
                apply_update=True,
            )
            # Safety review still runs over the pinned profile version.
            self.assertEqual(res.profile_version, 1)
            self.assertIsNotNone(res.safety_verdict)
            self.assertGreater(len(res.quarantined_records), 0)
            # But the weights cannot be proven to belong to v1: no old-version ranking is delivered,
            # and no checkpoint update is produced from unverified weights.
            self.assertFalse(res.weights_verified)
            self.assertEqual(res.resolution_reason, "MISSING_PINNED_CHECKPOINT")
            self.assertIsNone(res.next_checkpoint)
            self.assertIsNone(res.update_outcome)
            self.assertEqual(res.pre_rankings, res.post_rankings)
        finally:
            db.close()

    def test_pinned_checkpoint_is_reused_without_scanning_all_checkpoints(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            base = db.get_active_checkpoint()
            cands, cutoff_ts = generate_conservation_dataset(num_queries=2, lots_per_query=4, seed=63)
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            ranker = PaperRankerService(archive_db=db)
            res = ranker.run_batch(
                batch_id="pin-old",
                raw_candidates=cands,
                cutoff_ts=cutoff_ts,
                profile_version=1,
                apply_update=False,
            )
            self.assertTrue(res.weights_verified)
            self.assertEqual(res.resolution_reason, "PINNED_CHECKPOINT")
            self.assertEqual(res.base_checkpoint.checkpoint_id, base.checkpoint_id)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
