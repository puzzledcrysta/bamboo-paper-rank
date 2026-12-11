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


if __name__ == "__main__":
    unittest.main()
