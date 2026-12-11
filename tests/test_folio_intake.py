"""Unit tests for folio_intake slicing, padding masking, future cutoff, and shard routing."""

from __future__ import annotations

import unittest

from bamboo_paper_rank.folio_intake import FolioCandidate, FolioIntakeService


def _make_cand(
    qid: str,
    lot: str,
    *,
    weight: float = 1.0,
    is_pad: bool = False,
    eval_ts: float = 1000.0,
    shard: str = "shard-fuyang",
) -> FolioCandidate:
    return FolioCandidate(
        folio_query_id=qid,
        mill_lot_id=lot,
        laid_line_spacing_mm=1.35,
        chain_line_pitch_mm=25.0,
        basis_weight_gsm=22.0,
        fiber_length_mm=2.2,
        alkaline_ph=7.8,
        cie_lab_delta_e=2.1,
        expert_match_score=7.5,
        candidate_weight=weight,
        is_padding_cand=is_pad,
        eval_ts=eval_ts,
        archive_shard_id=shard,
    )


class TestFolioIntake(unittest.TestCase):
    def test_future_eval_window_strictly_excluded(self) -> None:
        intake = FolioIntakeService()
        items = [
            _make_cand("F1", "L1", eval_ts=1000.0),
            _make_cand("F1", "L2", eval_ts=1500.0),
            _make_cand("F1", "L3", eval_ts=1500.001),
            _make_cand("F1", "L4", eval_ts=2000.0),
        ]
        res = intake.ingest_candidates(items, cutoff_ts=1500.0)
        self.assertEqual(res.stats.accepted_active, 2)
        self.assertEqual(res.stats.future_excluded, 2)
        self.assertEqual([c.mill_lot_id for c in res.candidates], ["L1", "L2"])

    def test_padding_slots_tagged_and_zero_weight(self) -> None:
        intake = FolioIntakeService()
        items = [
            _make_cand("F1", "L1", weight=1.5, is_pad=False),
            _make_cand("F1", "PAD_NOISY", weight=99.0, is_pad=True),
            _make_cand("F1", "L_NEG", weight=-2.0, is_pad=False),
        ]
        res = intake.ingest_candidates(items)
        self.assertEqual(res.stats.accepted_active, 1)
        self.assertEqual(res.stats.padding_masked, 1)
        self.assertEqual(res.stats.invalid_weight_masked, 1)
        for cand in res.candidates[1:]:
            self.assertTrue(cand.is_padding_cand)
            self.assertEqual(cand.candidate_weight, 0.0)

    def test_micro_batch_slicing_with_padding_multiple(self) -> None:
        intake = FolioIntakeService()
        items = [_make_cand("F1", f"L{i}") for i in range(5)]
        batches = intake.slice_micro_batches(items, micro_batch_size=3, pad_to_multiple=True)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0].active_count, 3)
        self.assertEqual(batches[0].padding_count, 0)
        self.assertEqual(batches[1].active_count, 2)
        self.assertEqual(batches[1].padding_count, 1)
        self.assertTrue(batches[1].candidates[-1].is_padding_cand)
        self.assertEqual(batches[1].candidates[-1].candidate_weight, 0.0)

    def test_archive_shard_partitioning_deterministic(self) -> None:
        intake = FolioIntakeService()
        items = [
            _make_cand("F1", "L1", shard="shard-qianshan"),
            _make_cand("F1", "L2", shard="shard-fuyang"),
            _make_cand("F2", "L3", shard="shard-fuyang"),
        ]
        slices = intake.partition_archive_shards(items)
        self.assertEqual([s.archive_shard_id for s in slices], ["shard-fuyang", "shard-qianshan"])
        self.assertEqual(slices[0].active_count, 2)
        self.assertEqual(slices[1].active_count, 1)

    def test_group_by_folio_query_excludes_padding_and_sorts_canonically(self) -> None:
        intake = FolioIntakeService()
        items = [
            _make_cand("F2", "L_B"),
            _make_cand("F1", "L_Z"),
            _make_cand("F1", "L_A"),
            _make_cand("F1", "L_PAD", weight=0.0, is_pad=True),
        ]
        grouped = intake.group_by_folio_query(items)
        self.assertEqual(list(grouped.keys()), ["F1", "F2"])
        self.assertEqual([c.mill_lot_id for c in grouped["F1"]], ["L_A", "L_Z"])

    def test_invalid_micro_batch_size_and_round_trip_dict(self) -> None:
        intake = FolioIntakeService()
        cand = _make_cand("F9", "L9")
        restored = FolioCandidate.from_dict(cand.to_dict())
        self.assertEqual(restored, cand)
        with self.assertRaises(ValueError):
            intake.slice_micro_batches([cand], micro_batch_size=0)


if __name__ == "__main__":
    unittest.main()
