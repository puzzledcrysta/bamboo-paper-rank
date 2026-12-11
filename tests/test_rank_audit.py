"""Unit tests for rank_audit reconciliation digest, NDCG/RMSE metrics, parity, and batch hold."""

from __future__ import annotations

import unittest

from bamboo_paper_rank.archive_db import ArchiveDbService
from bamboo_paper_rank.folio_intake import FolioCandidate
from bamboo_paper_rank.folio_probe import generate_conservation_dataset
from bamboo_paper_rank.paper_ranker import PaperRankerService
from bamboo_paper_rank.rank_audit import AuditPolicy, RankAuditService


class TestRankAudit(unittest.TestCase):
    def test_audit_metrics_and_reconciliation_digest(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=4, lots_per_query=6, seed=19)
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            res = ranker.run_batch(batch_id="aud-1", raw_candidates=cands, cutoff_ts=cutoff_ts, apply_update=True)
            report = audit.audit_result(res)
            self.assertFalse(report.hold_recommended)
            self.assertEqual(report.status, "COMMITTED")
            self.assertEqual(len(report.reconciliation_digest), 24)
            self.assertGreaterEqual(report.metrics.post_ndcg_at_k, 0.0)
            self.assertLessEqual(report.metrics.post_ndcg_at_k, 1.000001)
            self.assertGreaterEqual(report.metrics.weighted_rmse, 0.0)
        finally:
            db.close()

    def test_score_drift_policy_triggers_anomalous_batch_hold(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=3, lots_per_query=5, seed=21)
            ranker = PaperRankerService(archive_db=db)
            strict_audit = RankAuditService(archive_db=db, policy=AuditPolicy(max_score_drift=1e-6))
            res = ranker.run_batch(batch_id="aud-drift", raw_candidates=cands, cutoff_ts=cutoff_ts, apply_update=True)
            outcome = strict_audit.commit_with_audit(res, commit_key="ck-drift-hold", expected_revision=1)
            self.assertTrue(outcome.audit.hold_recommended)
            self.assertIn("SCORE_DRIFT_EXCEEDED", outcome.audit.hold_reasons)
            self.assertEqual(outcome.commit_entry.status, "HELD")
            # Active checkpoint must remain untouched when held
            self.assertEqual(db.get_active_checkpoint().checkpoint_id, "ckpt-init-v1")
        finally:
            db.close()

    def test_commit_with_audit_idempotent_replay(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=3, lots_per_query=5, seed=23)
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            res = ranker.run_batch(batch_id="aud-idem", raw_candidates=cands, cutoff_ts=cutoff_ts, apply_update=True)
            o1 = audit.commit_with_audit(res, commit_key="ck-aud-idem", expected_revision=1)
            o2 = audit.commit_with_audit(res, commit_key="ck-aud-idem", expected_revision=1)
            self.assertFalse(o1.was_replayed)
            self.assertTrue(o2.was_replayed)
            self.assertEqual(o1.db_revision, 2)
            self.assertEqual(o2.db_revision, 2)
        finally:
            db.close()

    def test_compare_parity_detects_exact_match_and_mismatch(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            cands, cutoff_ts = generate_conservation_dataset(num_queries=3, lots_per_query=5, seed=29)
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            r_full = ranker.run_batch(batch_id="p-full", raw_candidates=cands, cutoff_ts=cutoff_ts, apply_update=True)
            r_shard = ranker.run_batch(
                batch_id="p-shard",
                raw_candidates=cands,
                cutoff_ts=cutoff_ts,
                apply_update=True,
                use_archive_shards=True,
            )
            r_diff = ranker.run_batch(
                batch_id="p-diff",
                raw_candidates=cands[:4],
                cutoff_ts=cutoff_ts,
                apply_update=True,
            )
            cmp_ok = audit.compare_parity(r_full, r_shard, "shard")
            cmp_bad = audit.compare_parity(r_full, r_diff, "subset")
            self.assertTrue(cmp_ok.passed)
            self.assertTrue(cmp_ok.digest_exact_match)
            self.assertFalse(cmp_bad.passed)
        finally:
            db.close()

    def test_empty_candidates_audit_scored_only(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            res = ranker.run_batch(batch_id="aud-empty", raw_candidates=[], apply_update=True)
            report = audit.audit_result(res)
            self.assertFalse(report.hold_recommended)
            self.assertEqual(report.status, "SCORED_ONLY")
            self.assertEqual(report.metrics.pre_ndcg_at_k, 1.0)
        finally:
            db.close()

    def test_safety_hold_propagates_to_audit_and_records_quarantines(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            bad = [
                FolioCandidate(
                    folio_query_id="F-BAD",
                    mill_lot_id=f"LOT-BAD-{i}",
                    laid_line_spacing_mm=1.4,
                    chain_line_pitch_mm=26.0,
                    basis_weight_gsm=24.0,
                    fiber_length_mm=2.1,
                    alkaline_ph=4.5,
                    cie_lab_delta_e=18.0,
                    expert_match_score=3.0,
                )
                for i in range(2)
            ]
            res = ranker.run_batch(batch_id="aud-bad", raw_candidates=bad, apply_update=True)
            outcome = audit.commit_with_audit(res, commit_key="ck-bad-hold", expected_revision=1)
            self.assertTrue(outcome.audit.hold_recommended)
            self.assertEqual(len(db.list_quarantined_lots()), 2)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
