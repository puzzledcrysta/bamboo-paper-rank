"""Unit tests for archive_db SQLite WAL persistence, locking, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bamboo_paper_rank.archive_db import (
    ArchiveDbService,
    OptimisticLockError,
    ProfileNotFoundError,
    QuarantinedLotRecord,
    RankerCheckpoint,
    StaleCheckpointError,
)


class TestArchiveDb(unittest.TestCase):
    def test_wal_file_initialization_and_default_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "archive.db"
            db = ArchiveDbService(db_file)
            try:
                profile = db.get_active_profile()
                ckpt = db.get_active_checkpoint()
                self.assertEqual(profile.profile_version, 1)
                self.assertEqual(ckpt.profile_version, 1)
                self.assertEqual(db.get_current_revision(), 1)
                self.assertTrue(db_file.exists())
            finally:
                db.close()

    def test_publish_profile_version_pins_and_bumps_revision(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1 = db.get_profile(1)
            v2 = db.publish_profile_version(
                feature_means=(1.6, 28.0, 26.0, 2.3, 7.9, 2.8),
                feature_scales=(0.3, 4.5, 5.5, 0.4, 0.5, 2.0),
                expected_revision=1,
            )
            self.assertEqual(v2.profile_version, 2)
            self.assertEqual(db.get_active_profile().profile_version, 2)
            self.assertEqual(db.get_profile(1).feature_means, v1.feature_means)
            self.assertEqual(db.get_current_revision(), 2)
        finally:
            db.close()

    def test_optimistic_lock_idempotency_and_rollback_isolation(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1_ckpt = db.get_active_checkpoint()
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            # Stale expected_revision=1 must fail
            with self.assertRaises(OptimisticLockError):
                db.commit_ranker_update(
                    commit_key="ck-stale",
                    batch_id="b-stale",
                    profile_version=2,
                    checkpoint=None,
                    expected_revision=1,
                    status="COMMITTED",
                    summary={},
                )

            new_ckpt = RankerCheckpoint(
                checkpoint_id="ckpt-v2-s0001",
                profile_version=2,
                step_index=1,
                weights=(-0.4, -0.2, -0.3, 0.5, 0.45, -0.8),
                bias=6.1,
                learning_rate=0.08,
                digest="abcd1234",
            )
            entry1, replayed1, rev1 = db.commit_ranker_update(
                commit_key="ck-idem-001",
                batch_id="b-idem",
                profile_version=2,
                checkpoint=new_ckpt,
                expected_revision=2,
                status="COMMITTED",
                summary={"ok": True},
            )
            entry2, replayed2, rev2 = db.commit_ranker_update(
                commit_key="ck-idem-001",
                batch_id="b-idem",
                profile_version=2,
                checkpoint=new_ckpt,
                expected_revision=2,
                status="COMMITTED",
                summary={"ok": True},
            )
            self.assertFalse(replayed1)
            self.assertTrue(replayed2)
            self.assertEqual(entry1.checkpoint_id, entry2.checkpoint_id)
            self.assertEqual(rev1, rev2)

            # Simulated mid-rollback failure must leave state completely clean
            with self.assertRaises(RuntimeError):
                db.rollback_to_version(
                    target_profile_version=1,
                    target_checkpoint_id=v1_ckpt.checkpoint_id,
                    simulate_failure=True,
                )
            self.assertEqual(db.get_active_profile().profile_version, 2)
            self.assertEqual(db.get_active_checkpoint().checkpoint_id, "ckpt-v2-s0001")

            rb = db.rollback_to_version(
                target_profile_version=1,
                target_checkpoint_id=v1_ckpt.checkpoint_id,
                reason="restore v1",
            )
            self.assertEqual(rb.active_profile_version, 1)
            self.assertEqual(db.get_active_checkpoint().checkpoint_id, v1_ckpt.checkpoint_id)
        finally:
            db.close()

    def test_quarantined_lots_persisted_with_held_batch(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            lot = QuarantinedLotRecord(
                batch_id="b-acid",
                folio_query_id="FOLIO-01",
                mill_lot_id="LOT-ACID-9",
                reason_code="ACIDIC_OR_ALKALINE_OUT_OF_RANGE",
                severity="CRITICAL",
                alkaline_ph=4.9,
                cie_lab_delta_e=2.1,
            )
            entry, replayed, rev = db.commit_ranker_update(
                commit_key="ck-hold-1",
                batch_id="b-acid",
                profile_version=1,
                checkpoint=None,
                expected_revision=1,
                status="HELD",
                summary={"hold": True},
                quarantined_lots=[lot],
            )
            self.assertFalse(replayed)
            self.assertEqual(entry.status, "HELD")
            self.assertEqual(rev, 1)
            stored = db.list_quarantined_lots()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0].mill_lot_id, "LOT-ACID-9")
        finally:
            db.close()

    def test_missing_profile_or_mismatched_checkpoint_raises(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            with self.assertRaises(ProfileNotFoundError):
                db.get_profile(99)
            with self.assertRaises(ProfileNotFoundError):
                db.rollback_to_version(target_profile_version=1, target_checkpoint_id="missing-ckpt")
        finally:
            db.close()

    def test_list_profiles_checkpoints_and_recent_commits(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            db.publish_profile_version(
                feature_means=(1.4, 26.0, 23.0, 2.1, 7.8, 3.1),
                feature_scales=(0.3, 5.0, 6.0, 0.4, 0.5, 2.0),
                expected_revision=1,
            )
            self.assertEqual(len(db.list_profiles()), 2)
            self.assertEqual(len(db.list_checkpoints()), 2)
            db.commit_ranker_update(
                commit_key="ck-list-1",
                batch_id="b-1",
                profile_version=2,
                checkpoint=None,
                expected_revision=2,
                status="SCORED_ONLY",
                summary={"n": 4},
            )
            commits = db.list_recent_commits(limit=10)
            self.assertEqual(len(commits), 1)
            self.assertEqual(commits[0].commit_key, "ck-list-1")
        finally:
            db.close()

    def test_rollback_persists_reason_in_same_transaction(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1_ckpt = db.get_active_checkpoint()
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            rb = db.rollback_to_version(1, v1_ckpt.checkpoint_id, reason="restore verified v1")
            events = db.list_rollback_events(limit=5)
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event.previous_profile_version, 2)
            self.assertEqual(event.active_profile_version, 1)
            self.assertEqual(event.active_checkpoint_id, v1_ckpt.checkpoint_id)
            self.assertEqual(event.reason, "restore verified v1")
            self.assertEqual(event.revision, rb.revision)
        finally:
            db.close()

    def test_failed_rollback_does_not_persist_reason(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1_ckpt = db.get_active_checkpoint()
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            with self.assertRaises(RuntimeError):
                db.rollback_to_version(
                    target_profile_version=1,
                    target_checkpoint_id=v1_ckpt.checkpoint_id,
                    reason="should not persist",
                    simulate_failure=True,
                )
            self.assertEqual(db.list_rollback_events(limit=5), [])
            self.assertEqual(db.get_active_profile().profile_version, 2)
        finally:
            db.close()

    def test_in_flight_checkpoint_rejected_after_rollback(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1_ckpt = db.get_active_checkpoint()
            db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.5, 2.1),
                expected_revision=1,
            )
            # An in-flight request pinned to v2 computed its next checkpoint before the rollback.
            stale_ckpt = RankerCheckpoint(
                checkpoint_id="ckpt-v2-inflight",
                profile_version=2,
                step_index=1,
                weights=(-0.4, -0.2, -0.3, 0.5, 0.45, -0.8),
                bias=6.1,
                learning_rate=0.08,
                digest="abcd1234",
            )
            db.rollback_to_version(1, v1_ckpt.checkpoint_id, reason="revert drift")
            with self.assertRaises(StaleCheckpointError):
                db.commit_ranker_update(
                    commit_key="ck-inflight",
                    batch_id="b-inflight",
                    profile_version=2,
                    checkpoint=stale_ckpt,
                    expected_revision=None,
                    status="COMMITTED",
                    summary={},
                )
            # The rollback state must be untouched: v1 profile with its own v1 checkpoint.
            active_p = db.get_active_profile()
            active_c = db.get_active_checkpoint()
            self.assertEqual(active_p.profile_version, 1)
            self.assertEqual(active_c.checkpoint_id, v1_ckpt.checkpoint_id)
            self.assertEqual(active_c.profile_version, 1)
            self.assertIsNone(db.get_commit_entry("ck-inflight"))
        finally:
            db.close()

    def test_checkpoint_for_profile_is_deterministic_on_created_at_tie(self) -> None:
        db = ArchiveDbService(":memory:")
        try:
            v1 = db.get_active_checkpoint()
            db._conn.execute("BEGIN IMMEDIATE")
            db._conn.execute(
                "INSERT INTO ranker_checkpoints VALUES (?,1,1,?,?,0.08,?,0,?)",
                ("ckpt-v1-s0001-aaaa", "[0.1,0.1,0.1,0.1,0.1,0.1]", 6.1, "digestx", v1.created_at),
            )
            db._conn.execute("COMMIT")
            chosen = db.get_checkpoint_for_profile(1)
            # Tie on created_at: must pick the higher step deterministically, not insertion order.
            self.assertEqual(chosen.checkpoint_id, "ckpt-v1-s0001-aaaa")
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
