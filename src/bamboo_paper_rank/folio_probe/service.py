"""Parity replay fuzzer, rollback dirty-state probe, and tracemalloc streaming benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from bamboo_paper_rank.archive_db.contracts import OptimisticLockError, StaleCheckpointError
from bamboo_paper_rank.archive_db.service import ArchiveDbService
from bamboo_paper_rank.fiber_norm.service import FiberNormService
from bamboo_paper_rank.folio_intake.contracts import FolioCandidate
from bamboo_paper_rank.folio_intake.service import FolioIntakeService, build_padding_slot
from bamboo_paper_rank.grain_gate.service import GrainGateService
from bamboo_paper_rank.laid_reduce.service import LaidReduceService
from bamboo_paper_rank.paper_ranker.service import PaperRankerService
from bamboo_paper_rank.rank_audit.service import RankAuditService

from .contracts import (
    FiveModeParityReport,
    MissingWeightsProbeReport,
    RollbackProbeReport,
    StreamingMemoryReport,
)

ARCHIVE_REGIONS: tuple[str, ...] = ("shard-fuyang", "shard-jiajiang", "shard-liancheng", "shard-qianshan")


def generate_conservation_dataset(
    *,
    num_queries: int = 6,
    lots_per_query: int = 8,
    seed: int = 202611,
    base_ts: float = 1700000000.0,
    include_padding: bool = True,
    include_future: bool = True,
    include_anomalies: bool = True,
    large_baseline_offset: float = 0.0,
) -> tuple[list[FolioCandidate], float]:
    """Generate a deterministic rare-book bamboo paper conservation retrieval dataset."""
    rng = random.Random(seed)
    cutoff_ts = base_ts + 3600.0
    candidates: list[FolioCandidate] = []

    for q_idx in range(num_queries):
        qid = f"FOLIO-MING-{q_idx + 1:03d}"
        for lot_idx in range(lots_per_query):
            shard = ARCHIVE_REGIONS[(q_idx + lot_idx) % len(ARCHIVE_REGIONS)]
            lot_id = f"LOT-{shard.split('-')[1][:2].upper()}-{q_idx + 1:02d}{lot_idx + 1:02d}"
            laid = round(rng.uniform(0.95, 2.05), 4)
            chain = round(rng.uniform(20.0, 34.0), 3)
            gsm = round(rng.uniform(16.0, 34.0) + large_baseline_offset, 4)
            fiber = round(rng.uniform(1.45, 2.85), 4)
            ph = round(rng.uniform(7.1, 8.6), 3)
            delta_e = round(rng.uniform(0.6, 6.2), 3)
            target = round(
                max(
                    0.5,
                    min(
                        9.8,
                        7.6 - 0.9 * abs(laid - 1.35) - 0.06 * abs((gsm - large_baseline_offset) - 22.0)
                        + 0.75 * (fiber - 1.8) + 0.35 * (ph - 7.5) - 0.42 * delta_e + rng.uniform(-0.15, 0.15),
                    ),
                ),
                4,
            )
            candidates.append(
                FolioCandidate(
                    qid, lot_id, laid, chain, gsm, fiber, ph, delta_e, target,
                    round(rng.uniform(0.6, 1.8), 4), False, base_ts + rng.uniform(0.0, 3400.0), shard,
                )
            )
        if include_anomalies and q_idx % 2 == 0:
            candidates.append(
                FolioCandidate(
                    qid, f"LOT-ACID-{q_idx + 1:03d}", 1.40, 26.0, 24.0 + large_baseline_offset,
                    2.1, 5.1, 2.2, 9.5, 1.5, False, base_ts + 1200.0, "shard-fuyang",
                )
            )
        if include_future and q_idx % 3 == 0:
            candidates.append(
                FolioCandidate(
                    qid, f"LOT-FUTURE-{q_idx + 1:03d}", 1.35, 25.0, 22.0 + large_baseline_offset,
                    2.3, 7.8, 1.1, 9.9, 2.0, False, cutoff_ts + 900.0, "shard-jiajiang",
                )
            )
        if include_padding:
            candidates.append(build_padding_slot(qid, q_idx, "shard-pad", base_ts + 10.0))

    return candidates, cutoff_ts


class FolioProbeService:
    """Runs 5-mode parity fuzzing, rollback dirty-state replay, and streaming memory benchmarks."""

    def __init__(self, archive_db: ArchiveDbService | None = None) -> None:
        self._db = archive_db

    def run_five_mode_parity_probe(
        self,
        candidates: Sequence[FolioCandidate] | None = None,
        cutoff_ts: float | None = None,
        seed: int = 202611,
        micro_batch_size: int = 7,
    ) -> FiveModeParityReport:
        """Compare single, micro-batch, full-batch, shuffled, and multi-shard execution modes."""
        if candidates is None:
            candidates, cutoff_ts = generate_conservation_dataset(seed=seed)

        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            base_ckpt = db.get_active_checkpoint()

            full_res = ranker.run_batch(
                batch_id="probe-full", raw_candidates=candidates, cutoff_ts=cutoff_ts, base_checkpoint=base_ckpt
            )
            single_res = ranker.run_batch(
                batch_id="probe-single", raw_candidates=candidates, cutoff_ts=cutoff_ts,
                base_checkpoint=base_ckpt, micro_batch_size=1,
            )
            padded = list(candidates) + [build_padding_slot(slot_index=900 + i) for i in range(5)]
            micro_res = ranker.run_batch(
                batch_id="probe-micro", raw_candidates=padded, cutoff_ts=cutoff_ts,
                base_checkpoint=base_ckpt, micro_batch_size=micro_batch_size,
            )
            shuffled = list(candidates)
            random.Random(seed + 97).shuffle(shuffled)
            shuffled_res = ranker.run_batch(
                batch_id="probe-shuffled", raw_candidates=shuffled, cutoff_ts=cutoff_ts, base_checkpoint=base_ckpt
            )
            sharded_res = ranker.run_batch(
                batch_id="probe-sharded", raw_candidates=shuffled, cutoff_ts=cutoff_ts,
                base_checkpoint=base_ckpt, use_archive_shards=True,
            )

            comparisons = (
                audit.compare_parity(full_res, single_res, "single_candidate"),
                audit.compare_parity(full_res, micro_res, f"micro_batch_{micro_batch_size}_padded"),
                audit.compare_parity(full_res, shuffled_res, "shuffled_order"),
                audit.compare_parity(full_res, sharded_res, "archive_shard_partition"),
            )
            return FiveModeParityReport(
                all(c.passed for c in comparisons),
                audit.build_reconciliation_digest(full_res),
                full_res.reduction.active_count,
                full_res.reduction.padding_skipped,
                full_res.reduction.quarantined_skipped,
                comparisons,
            )
        finally:
            db.close()

    def run_rollback_isolation_probe(self, seed: int = 202611) -> RollbackProbeReport:
        """Replay concurrent version bump, stale lock failure, failed rollback, and clean recovery."""
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            candidates, cutoff_ts = generate_conservation_dataset(num_queries=4, lots_per_query=5, seed=seed)

            v1_ckpt = db.get_active_checkpoint()
            rev_v1 = db.get_current_revision()
            baseline_v1 = ranker.run_batch(
                batch_id="rb-base", raw_candidates=candidates, cutoff_ts=cutoff_ts,
                profile_version=1, base_checkpoint=v1_ckpt, apply_update=False,
            )

            v2_profile = db.publish_profile_version(
                (1.55, 27.5, 25.5, 2.05, 7.7, 3.6), (0.40, 5.0, 6.0, 0.50, 0.60, 2.2), expected_revision=rev_v1
            )
            v2_ckpt = db.get_active_checkpoint()
            rev_v2 = db.get_current_revision()

            stale_rejected = False
            in_flight = ranker.run_batch(
                batch_id="rb-stale", raw_candidates=candidates, cutoff_ts=cutoff_ts,
                profile_version=1, base_checkpoint=v1_ckpt, apply_update=True,
            )
            try:
                audit.commit_with_audit(in_flight, commit_key="commit-stale-v1", expected_revision=rev_v1)
            except OptimisticLockError:
                stale_rejected = True

            # A request pinned to the soon-to-be-rolled-back v2 is still in flight when the rollback
            # lands; it must not be able to activate a v2 checkpoint over the restored v1 profile.
            v2_in_flight = ranker.run_batch(
                batch_id="rb-stale-v2", raw_candidates=candidates, cutoff_ts=cutoff_ts,
                profile_version=2, base_checkpoint=v2_ckpt, apply_update=True,
            )

            failed_rb_clean = False
            try:
                db.rollback_to_version(1, v1_ckpt.checkpoint_id, "simulated failure", simulate_failure=True)
            except RuntimeError:
                failed_rb_clean = (
                    db.get_active_profile().profile_version == v2_profile.profile_version
                    and db.get_active_checkpoint().checkpoint_id == v2_ckpt.checkpoint_id
                    and db.get_current_revision() == rev_v2
                )

            rb = db.rollback_to_version(1, v1_ckpt.checkpoint_id, "restore verified v1 calibration")
            active_p = db.get_active_profile()
            active_c = db.get_active_checkpoint()
            atomic_ok = (
                active_p.profile_version == 1 and active_c.checkpoint_id == v1_ckpt.checkpoint_id and rb.revision == rev_v2 + 1
            )
            # The rollback reason must be durable in the same transaction as the version switch,
            # otherwise reconciliation cannot attribute the version change to its cause.
            reason_persisted = any(
                e.reason == "restore verified v1 calibration" and e.revision == rb.revision
                for e in db.list_rollback_events(limit=5)
            )
            # An in-flight request computed against the pre-rollback version must not be able to
            # re-activate its checkpoint after the rollback (that would mix versions in place).
            stale_ckpt_rejected = False
            try:
                audit.commit_with_audit(v2_in_flight, commit_key="commit-stale-ckpt", expected_revision=None)
            except StaleCheckpointError:
                stale_ckpt_rejected = True
            post_commit_p = db.get_active_profile()
            post_commit_c = db.get_active_checkpoint()
            stale_kept_consistent = (
                post_commit_p.profile_version == 1 and post_commit_c.checkpoint_id == v1_ckpt.checkpoint_id
                and post_commit_c.profile_version == 1
            )
            post_rb = ranker.run_batch(
                batch_id="rb-post", raw_candidates=candidates, cutoff_ts=cutoff_ts, apply_update=False
            )
            parity = audit.compare_parity(baseline_v1, post_rb, "post_rollback_v1")

            return RollbackProbeReport(
                stale_rejected and failed_rb_clean and atomic_ok and parity.passed
                and reason_persisted and stale_ckpt_rejected and stale_kept_consistent,
                stale_rejected, failed_rb_clean, atomic_ok, parity.passed,
                stale_ckpt_rejected, reason_persisted,
                active_p.profile_version, active_c.checkpoint_id, db.get_current_revision(),
            )
        finally:
            db.close()

    def run_missing_weights_probe(self, seed: int = 202611) -> MissingWeightsProbeReport:
        """Replay a missing old-version checkpoint: safety review runs, unverified rankings are blocked."""
        db = ArchiveDbService(":memory:")
        try:
            ranker = PaperRankerService(archive_db=db)
            audit = RankAuditService(archive_db=db)
            candidates, cutoff_ts = generate_conservation_dataset(num_queries=4, lots_per_query=5, seed=seed)
            rev_v1 = db.get_current_revision()
            db.publish_profile_version(
                (1.55, 27.5, 25.5, 2.05, 7.7, 3.6), (0.40, 5.0, 6.0, 0.50, 0.60, 2.2), expected_revision=rev_v1
            )
            # Simulate the old v1 weights having been pruned while v2 is active.
            db._conn.execute("DELETE FROM ranker_checkpoints WHERE profile_version = 1")

            res = ranker.run_batch(
                batch_id="rb-missing", raw_candidates=candidates, cutoff_ts=cutoff_ts,
                profile_version=1, apply_update=True,
            )
            outcome = audit.commit_with_audit(
                res, commit_key="commit-missing-weights", expected_revision=db.get_current_revision()
            )
            safety_review_ran = res.safety_verdict is not None and res.quarantined_records is not None
            update_blocked = res.next_checkpoint is None and res.update_outcome is None
            rankings_not_delivered = not res.weights_verified and res.resolution_reason == "MISSING_PINNED_CHECKPOINT"
            commit_held = (
                outcome.audit.hold_recommended
                and "WEIGHTS_UNVERIFIED_FOR_PINNED_PROFILE" in outcome.audit.hold_reasons
                and outcome.commit_entry.status == "HELD"
            )
            active_unchanged = db.get_active_checkpoint().profile_version == 2
            return MissingWeightsProbeReport(
                safety_review_ran and update_blocked and rankings_not_delivered and commit_held and active_unchanged,
                safety_review_ran, rankings_not_delivered, update_blocked, commit_held,
                outcome.audit.hold_reasons, res.resolution_reason,
            )
        finally:
            db.close()

    def run_streaming_memory_benchmark(
        self,
        *,
        total_items: int = 600,
        total_batches: int = 30,
        num_queries: int = 12,
        seed: int = 202611,
        max_peak_kib: float = 4096.0,
    ) -> StreamingMemoryReport:
        """Stream candidates batch-by-batch into a bounded-memory sufficient-statistic reducer."""
        items_count = max(1, int(total_items))
        batches_count = max(1, int(total_batches))
        per_batch = max(1, items_count // batches_count)

        db = ArchiveDbService(":memory:")
        try:
            profile = db.get_active_profile()
            ckpt = db.get_active_checkpoint()
            intake = FolioIntakeService()
            norm = FiberNormService(archive_db=db)
            gate = GrainGateService()
            reducer = LaidReduceService()
            acc = reducer.create_accumulator(profile.profile_version, shard_label="stream")

            rng = random.Random(seed)
            base_ts = 1700000000.0
            cutoff_ts = base_ts + 5000.0

            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()

            produced = 0
            for b_idx in range(batches_count):
                rem = items_count - produced
                if rem <= 0:
                    break
                cur_size = rem if b_idx == batches_count - 1 else min(per_batch, rem)
                chunk = [
                    FolioCandidate(
                        f"FOLIO-STREAM-{(produced + j) % num_queries:03d}",
                        f"LOT-STR-{produced + j:06d}",
                        1.0 + ((produced + j) % 11) * 0.1,
                        22.0 + ((produced + j) % 9) * 1.2,
                        18.0 + ((produced + j) % 13) * 1.1,
                        1.6 + ((produced + j) % 7) * 0.16,
                        7.4 + ((produced + j) % 5) * 0.22,
                        1.0 + ((produced + j) % 8) * 0.6,
                        4.5 + rng.uniform(0.0, 4.5),
                        1.0,
                        ((produced + j) % 29 == 0),
                        base_ts + ((produced + j) % 4000),
                        ARCHIVE_REGIONS[(produced + j) % len(ARCHIVE_REGIONS)],
                    )
                    for j in range(cur_size)
                ]
                produced += len(chunk)
                ing = intake.ingest_candidates(chunk, cutoff_ts=cutoff_ts)
                nrep = norm.normalize_batch(ing.candidates, profile=profile)
                grep = gate.evaluate_batch(nrep.items, profile=profile, batch_id=f"stream-{b_idx}")
                acc.merge_inplace(
                    reducer.accumulate_batch(grep.items, ckpt.weights, ckpt.bias, profile.profile_version, f"s-{b_idx}")
                )

            result = reducer.finalize_reduction(acc)
            elapsed = max(1e-6, time.perf_counter() - t0)
            current_bytes, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()

            peak_kib = peak_bytes / 1024.0
            return StreamingMemoryReport(
                peak_kib <= max_peak_kib and result.active_count > 0,
                produced, batches_count, result.active_count, elapsed,
                produced / elapsed, peak_kib, current_bytes / 1024.0, result.reduction_digest,
            )
        finally:
            db.close()
