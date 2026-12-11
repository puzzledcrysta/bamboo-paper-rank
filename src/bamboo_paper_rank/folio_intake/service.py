"""Intake service for eval-window cutoff filtering, padding masking, slicing, and shard routing."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from .contracts import (
    FolioCandidate,
    FolioMicroBatch,
    IntakeResult,
    IntakeStats,
    ShardSlice,
)


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def build_padding_slot(
    folio_query_id: str = "__PAD_FOLIO__",
    slot_index: int = 0,
    archive_shard_id: str = "shard-pad",
    eval_ts: float = 0.0,
) -> FolioCandidate:
    """Construct a canonical zero-weight padding slot used to align micro-batch widths."""
    return FolioCandidate(
        folio_query_id=folio_query_id,
        mill_lot_id=f"__PAD_LOT_{slot_index:04d}__",
        laid_line_spacing_mm=0.0,
        chain_line_pitch_mm=0.0,
        basis_weight_gsm=0.0,
        fiber_length_mm=0.0,
        alkaline_ph=7.0,
        cie_lab_delta_e=0.0,
        expert_match_score=0.0,
        candidate_weight=0.0,
        is_padding_cand=True,
        eval_ts=eval_ts,
        archive_shard_id=archive_shard_id,
    )


class FolioIntakeService:
    """Validates, masks, filters by eval cutoff, and slices bamboo-paper candidates."""

    def ingest_candidates(
        self,
        raw_candidates: Iterable[FolioCandidate],
        cutoff_ts: float | None = None,
        canonical_sort: bool = False,
        drop_padding: bool = False,
    ) -> IntakeResult:
        """Filter out future-window entries and enforce strict zero weight on padding slots."""
        cleaned: list[FolioCandidate] = []
        total_received = accepted_active = padding_masked = future_excluded = invalid_weight_masked = 0

        for cand in raw_candidates:
            total_received += 1
            if cutoff_ts is not None and (not _is_finite(cand.eval_ts) or float(cand.eval_ts) > float(cutoff_ts)):
                future_excluded += 1
                continue

            is_pad = bool(cand.is_padding_cand)
            weight_ok = _is_finite(cand.candidate_weight) and float(cand.candidate_weight) > 0.0
            score_ok = _is_finite(cand.expert_match_score)
            empty_id = not cand.folio_query_id.strip() or not cand.mill_lot_id.strip()
            shard_id = cand.archive_shard_id or "shard-default"
            ts_val = float(cand.eval_ts) if _is_finite(cand.eval_ts) else 0.0

            if is_pad or empty_id:
                padding_masked += 1
                if not drop_padding:
                    cleaned.append(
                        FolioCandidate(
                            cand.folio_query_id or "__PAD_FOLIO__", cand.mill_lot_id or "__PAD_LOT__",
                            0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, True, ts_val, shard_id,
                        )
                    )
                continue

            if not weight_ok or not score_ok:
                invalid_weight_masked += 1
                if not drop_padding:
                    cleaned.append(
                        FolioCandidate(
                            cand.folio_query_id, cand.mill_lot_id,
                            cand.laid_line_spacing_mm, cand.chain_line_pitch_mm, cand.basis_weight_gsm,
                            cand.fiber_length_mm, cand.alkaline_ph, cand.cie_lab_delta_e,
                            0.0 if not score_ok else float(cand.expert_match_score), 0.0, True, ts_val, shard_id,
                        )
                    )
                continue

            accepted_active += 1
            cleaned.append(
                FolioCandidate(
                    cand.folio_query_id, cand.mill_lot_id,
                    float(cand.laid_line_spacing_mm), float(cand.chain_line_pitch_mm),
                    float(cand.basis_weight_gsm), float(cand.fiber_length_mm),
                    float(cand.alkaline_ph), float(cand.cie_lab_delta_e),
                    float(cand.expert_match_score), float(cand.candidate_weight), False, ts_val, shard_id,
                )
            )

        if canonical_sort:
            cleaned.sort(key=lambda item: (item.is_padding_cand, item.canonical_key()))

        stats = IntakeStats(total_received, accepted_active, padding_masked, future_excluded, invalid_weight_masked)
        return IntakeResult(candidates=tuple(cleaned), cutoff_ts=cutoff_ts, stats=stats)

    def slice_micro_batches(
        self,
        candidates: Sequence[FolioCandidate],
        micro_batch_size: int,
        pad_to_multiple: bool = False,
        shard_label: str = "shard-mixed",
    ) -> list[FolioMicroBatch]:
        """Slice candidate list into contiguous micro-batches with optional zero-weight padding."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be a positive integer")
        if not candidates:
            return []

        batches: list[FolioMicroBatch] = []
        pad_counter = 0
        for idx in range(0, len(candidates), micro_batch_size):
            chunk = list(candidates[idx : idx + micro_batch_size])
            if pad_to_multiple and len(chunk) < micro_batch_size:
                for _ in range(micro_batch_size - len(chunk)):
                    chunk.append(build_padding_slot(slot_index=pad_counter, archive_shard_id=shard_label))
                    pad_counter += 1
            pad_cnt = sum(1 for c in chunk if c.is_padding_cand or c.candidate_weight <= 0.0)
            batches.append(
                FolioMicroBatch(len(batches), shard_label, tuple(chunk), len(chunk) - pad_cnt, pad_cnt)
            )
        return batches

    def partition_archive_shards(
        self,
        candidates: Sequence[FolioCandidate],
        shard_count: int | None = None,
    ) -> list[ShardSlice]:
        """Partition candidates by explicit archive_shard_id or deterministic round-robin shards."""
        buckets: dict[str, list[FolioCandidate]] = defaultdict(list)
        if shard_count is not None and shard_count > 0:
            for idx, cand in enumerate(candidates):
                buckets[f"archive-shard-{idx % shard_count:02d}"].append(cand)
        else:
            for cand in candidates:
                buckets[cand.archive_shard_id or "shard-default"].append(cand)

        slices: list[ShardSlice] = []
        for shard_id in sorted(buckets.keys()):
            items = tuple(buckets[shard_id])
            pad_cnt = sum(1 for c in items if c.is_padding_cand or c.candidate_weight <= 0.0)
            slices.append(ShardSlice(shard_id, items, len(items) - pad_cnt, pad_cnt))
        return slices

    def group_by_folio_query(
        self,
        candidates: Sequence[FolioCandidate],
        include_padding: bool = False,
    ) -> dict[str, list[FolioCandidate]]:
        """Group candidates by folio_query_id with deterministic canonical lot ordering."""
        grouped: dict[str, list[FolioCandidate]] = defaultdict(list)
        for cand in candidates:
            if not include_padding and (cand.is_padding_cand or cand.candidate_weight <= 0.0):
                continue
            grouped[cand.folio_query_id].append(cand)
        return {qid: sorted(items, key=lambda c: c.canonical_key()) for qid, items in sorted(grouped.items())}
