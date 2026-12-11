"""Unit tests for laid_reduce 5-mode numerical equivalence and zero-padding invariance."""

from __future__ import annotations

import random
import unittest
from collections import defaultdict

from bamboo_paper_rank.archive_db import build_default_profile
from bamboo_paper_rank.fiber_norm import FiberNormService
from bamboo_paper_rank.folio_intake import FolioIntakeService
from bamboo_paper_rank.folio_intake.service import build_padding_slot
from bamboo_paper_rank.folio_probe import generate_conservation_dataset
from bamboo_paper_rank.grain_gate import GrainGateService
from bamboo_paper_rank.laid_reduce import LaidReduceService

TEST_WEIGHTS = (-0.42, -0.25, -0.30, 0.55, 0.48, -0.85)
TEST_BIAS = 6.2


class TestLaidReduce(unittest.TestCase):
    def _prepare_gated(self, cands, cutoff_ts):
        profile = build_default_profile()
        intake = FolioIntakeService()
        norm = FiberNormService()
        gate = GrainGateService()
        ing = intake.ingest_candidates(cands, cutoff_ts=cutoff_ts)
        nrep = norm.normalize_batch(ing.candidates, profile=profile)
        grep = gate.evaluate_batch(nrep.items, profile=profile)
        return grep.items

    def test_five_mode_exact_parity(self) -> None:
        cands, cutoff_ts = generate_conservation_dataset(num_queries=5, lots_per_query=6, seed=77)
        gated = self._prepare_gated(cands, cutoff_ts)
        reducer = LaidReduceService(pairwise_alpha=0.35)

        # Full batch
        full_res = reducer.reduce_direct(gated, TEST_WEIGHTS, TEST_BIAS, profile_version=1)

        # Single-candidate streaming
        single_acc = reducer.create_accumulator(profile_version=1, shard_label="single")
        for g in gated:
            reducer.accumulate_candidate(single_acc, g, TEST_WEIGHTS, TEST_BIAS)
        single_res = reducer.finalize_reduction(single_acc)

        # Micro-batch (size 4)
        mb_partials = [
            reducer.accumulate_batch(gated[i : i + 4], TEST_WEIGHTS, TEST_BIAS, profile_version=1)
            for i in range(0, len(gated), 4)
        ]
        mb_res = reducer.finalize_reduction(reducer.merge_accumulators(mb_partials))

        # Shuffled order
        rng = random.Random(1234)
        shuffled = list(gated)
        rng.shuffle(shuffled)
        shuf_res = reducer.reduce_direct(shuffled, TEST_WEIGHTS, TEST_BIAS, profile_version=1)

        # Multi-shard archive partition
        by_shard = defaultdict(list)
        for g in shuffled:
            by_shard[g.normalized.candidate.archive_shard_id].append(g)
        shard_partials = [
            reducer.accumulate_batch(by_shard[s], TEST_WEIGHTS, TEST_BIAS, profile_version=1, shard_label=s)
            for s in sorted(by_shard.keys())
        ]
        shard_res = reducer.finalize_reduction(reducer.merge_accumulators(shard_partials))

        for other in (single_res, mb_res, shuf_res, shard_res):
            self.assertEqual(full_res.reduction_digest, other.reduction_digest)
            self.assertEqual(full_res.grad_weights, other.grad_weights)
            self.assertEqual(full_res.grad_bias, other.grad_bias)
            self.assertEqual(full_res.total_loss, other.total_loss)
            self.assertEqual(full_res.active_count, other.active_count)

    def test_padding_slots_contribute_exact_zero(self) -> None:
        cands, cutoff_ts = generate_conservation_dataset(
            num_queries=3, lots_per_query=4, seed=99, include_padding=False
        )
        extra_pads = [build_padding_slot(folio_query_id="FOLIO-MING-001", slot_index=i) for i in range(15)]
        gated_clean = self._prepare_gated(cands, cutoff_ts)
        gated_padded = self._prepare_gated(cands + extra_pads, cutoff_ts)

        reducer = LaidReduceService()
        r_clean = reducer.reduce_direct(gated_clean, TEST_WEIGHTS, TEST_BIAS, profile_version=1)
        r_padded = reducer.reduce_direct(gated_padded, TEST_WEIGHTS, TEST_BIAS, profile_version=1)

        self.assertEqual(r_clean.grad_weights, r_padded.grad_weights)
        self.assertEqual(r_clean.grad_bias, r_padded.grad_bias)
        self.assertEqual(r_clean.total_loss, r_padded.total_loss)
        self.assertEqual(r_clean.reduction_digest, r_padded.reduction_digest)
        self.assertEqual(r_padded.padding_skipped, 15)

    def test_profile_version_mismatch_rejected(self) -> None:
        reducer = LaidReduceService()
        acc1 = reducer.create_accumulator(profile_version=1)
        acc2 = reducer.create_accumulator(profile_version=2)
        with self.assertRaises(ValueError):
            reducer.merge_accumulators([acc1, acc2])

    def test_empty_accumulator_returns_zero_gradient(self) -> None:
        reducer = LaidReduceService()
        acc = reducer.create_accumulator(profile_version=1)
        res = reducer.finalize_reduction(acc)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.grad_weights, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(res.total_loss, 0.0)

    def test_pairwise_alpha_bounds_and_pure_pointwise_mode(self) -> None:
        with self.assertRaises(ValueError):
            LaidReduceService(pairwise_alpha=1.5)
        cands, cutoff_ts = generate_conservation_dataset(num_queries=2, lots_per_query=4, seed=11)
        gated = self._prepare_gated(cands, cutoff_ts)
        reducer = LaidReduceService(pairwise_alpha=0.0)
        res = reducer.reduce_direct(gated, TEST_WEIGHTS, TEST_BIAS, profile_version=1)
        self.assertAlmostEqual(res.total_loss, res.pointwise_loss, places=12)

    def test_accumulator_serialization_contains_sorted_queries(self) -> None:
        cands, cutoff_ts = generate_conservation_dataset(num_queries=3, lots_per_query=3, seed=55)
        gated = self._prepare_gated(cands, cutoff_ts)
        reducer = LaidReduceService()
        acc = reducer.accumulate_batch(gated, TEST_WEIGHTS, TEST_BIAS, profile_version=1)
        payload = acc.to_dict()
        qids = list(payload["query_stats"].keys())
        self.assertEqual(qids, sorted(qids))
        self.assertEqual(payload["profile_version"], 1)


if __name__ == "__main__":
    unittest.main()
