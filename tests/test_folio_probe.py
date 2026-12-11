"""Unit tests for folio_probe 5-mode fuzzer, rollback dirty-state probe, and memory benchmark."""

from __future__ import annotations

import unittest

from bamboo_paper_rank.folio_probe import FolioProbeService, generate_conservation_dataset


class TestFolioProbe(unittest.TestCase):
    def test_five_mode_parity_probe_passes_with_padding_and_anomalies(self) -> None:
        probe = FolioProbeService()
        report = probe.run_five_mode_parity_probe(seed=202611, micro_batch_size=5)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.comparisons), 4)
        for comp in report.comparisons:
            self.assertTrue(comp.passed, f"Mode {comp.mode_name} failed parity")
            self.assertTrue(comp.ranking_exact_match)
            self.assertTrue(comp.digest_exact_match)
            self.assertLessEqual(comp.max_grad_abs_diff, 1e-12)

    def test_five_mode_parity_with_varying_micro_batch_sizes(self) -> None:
        probe = FolioProbeService()
        cands, cutoff = generate_conservation_dataset(num_queries=4, lots_per_query=7, seed=88)
        r3 = probe.run_five_mode_parity_probe(candidates=cands, cutoff_ts=cutoff, micro_batch_size=3)
        r11 = probe.run_five_mode_parity_probe(candidates=cands, cutoff_ts=cutoff, micro_batch_size=11)
        self.assertTrue(r3.passed)
        self.assertTrue(r11.passed)
        self.assertEqual(r3.reference_digest, r11.reference_digest)

    def test_concurrent_rollback_dirty_state_probe(self) -> None:
        probe = FolioProbeService()
        report = probe.run_rollback_isolation_probe(seed=202611)
        self.assertTrue(report.passed)
        self.assertTrue(report.stale_lock_rejected)
        self.assertTrue(report.failed_rollback_clean)
        self.assertTrue(report.atomic_rollback_verified)
        self.assertTrue(report.post_rollback_parity_verified)
        self.assertTrue(report.stale_checkpoint_rejected)
        self.assertTrue(report.reason_persisted)
        self.assertEqual(report.active_profile_after, 1)

    def test_missing_weights_probe_runs_safety_and_blocks_delivery(self) -> None:
        probe = FolioProbeService()
        report = probe.run_missing_weights_probe(seed=202611)
        self.assertTrue(report.passed)
        self.assertTrue(report.safety_review_ran)
        self.assertTrue(report.rankings_not_delivered)
        self.assertTrue(report.update_blocked)
        self.assertTrue(report.commit_held)
        self.assertIn("WEIGHTS_UNVERIFIED_FOR_PINNED_PROFILE", report.hold_reasons)

    def test_streaming_bounded_memory_benchmark(self) -> None:
        probe = FolioProbeService()
        rep_small = probe.run_streaming_memory_benchmark(total_items=120, total_batches=6, seed=42)
        rep_large = probe.run_streaming_memory_benchmark(total_items=360, total_batches=18, seed=42)
        self.assertTrue(rep_small.passed)
        self.assertTrue(rep_large.passed)
        self.assertEqual(rep_large.total_items, 360)
        self.assertLess(rep_large.peak_kib, 4096.0)
        self.assertGreater(rep_large.items_per_sec, 100.0)

    def test_dataset_generator_deterministic_and_supports_offset(self) -> None:
        c1, t1 = generate_conservation_dataset(num_queries=3, lots_per_query=4, seed=505)
        c2, t2 = generate_conservation_dataset(num_queries=3, lots_per_query=4, seed=505)
        self.assertEqual(c1, c2)
        self.assertEqual(t1, t2)
        c_off, _ = generate_conservation_dataset(
            num_queries=2, lots_per_query=3, seed=505, large_baseline_offset=1e6, include_padding=False
        )
        self.assertTrue(all(c.basis_weight_gsm > 1e6 for c in c_off))

    def test_probe_reports_serialize_cleanly(self) -> None:
        probe = FolioProbeService()
        p = probe.run_five_mode_parity_probe(seed=101).to_dict()
        r = probe.run_rollback_isolation_probe(seed=101).to_dict()
        m = probe.run_streaming_memory_benchmark(total_items=120, total_batches=6, seed=101).to_dict()
        self.assertIn("comparisons", p)
        self.assertIn("final_revision", r)
        self.assertIn("peak_kib", m)


if __name__ == "__main__":
    unittest.main()
