"""Bamboo-paper ranking weight updates, gradient clipping, and tie-broken top-K scoring."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from bamboo_paper_rank.archive_db.contracts import ProfileNotFoundError, RankerCheckpoint, RankProfile
from bamboo_paper_rank.archive_db.service import ArchiveDbService, compute_weights_digest
from bamboo_paper_rank.fiber_norm.contracts import FEATURE_COUNT
from bamboo_paper_rank.fiber_norm.service import FiberNormService
from bamboo_paper_rank.folio_intake.contracts import FolioCandidate
from bamboo_paper_rank.folio_intake.service import FolioIntakeService
from bamboo_paper_rank.grain_gate.contracts import GatedCandidate
from bamboo_paper_rank.grain_gate.service import GrainGateService
from bamboo_paper_rank.laid_reduce.contracts import ReducedGradientResult
from bamboo_paper_rank.laid_reduce.service import LaidReduceService

from .contracts import (
    PaperRankResult,
    RankedLotScore,
    RankerConfig,
    WeightUpdateOutcome,
)


class PaperRankerService:
    """Executes deterministic bamboo-paper candidate scoring and clipped weight updates."""

    def __init__(
        self,
        archive_db: ArchiveDbService,
        config: RankerConfig | None = None,
        intake_service: FolioIntakeService | None = None,
        norm_service: FiberNormService | None = None,
        gate_service: GrainGateService | None = None,
        reduce_service: LaidReduceService | None = None,
    ) -> None:
        self._db = archive_db
        self._config = config or RankerConfig()
        self._intake = intake_service or FolioIntakeService()
        self._norm = norm_service or FiberNormService(archive_db=archive_db)
        self._gate = gate_service or GrainGateService()
        self._reducer = reduce_service or LaidReduceService(pairwise_alpha=self._config.pairwise_alpha)

    @property
    def config(self) -> RankerConfig:
        return self._config

    def compute_step_size(self, step_index: int) -> float:
        """Inverse square-root step-size decay bounded below by min_learning_rate."""
        decayed = self._config.base_learning_rate / math.sqrt(1.0 + self._config.decay_rate * max(0, int(step_index)))
        return max(self._config.min_learning_rate, round(decayed, 12))

    def clip_gradients(
        self,
        grad_weights: Sequence[float],
        grad_bias: float,
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        """Clip combined L2 gradient norm to max_grad_norm to prevent weight explosion."""
        sq_sum = math.fsum(float(g) * float(g) for g in grad_weights) + float(grad_bias) ** 2
        raw_norm = math.sqrt(max(0.0, sq_sum))
        limit = self._config.max_grad_norm
        if raw_norm <= limit or raw_norm <= 0.0:
            return tuple(float(g) for g in grad_weights), float(grad_bias), raw_norm, raw_norm, False
        scale = limit / raw_norm
        return tuple(float(g) * scale for g in grad_weights), float(grad_bias) * scale, raw_norm, limit, True

    def apply_gradient_step(
        self,
        checkpoint: RankerCheckpoint,
        reduction: ReducedGradientResult,
    ) -> tuple[WeightUpdateOutcome, RankerCheckpoint]:
        """Compute L2-regularized, clipped gradient step and construct next checkpoint."""
        reg_grads = tuple(
            float(reduction.grad_weights[i]) + self._config.l2_penalty * float(checkpoint.weights[i])
            for i in range(FEATURE_COUNT)
        )
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = self.clip_gradients(reg_grads, reduction.grad_bias)
        next_step = checkpoint.step_index + 1
        lr = self.compute_step_size(checkpoint.step_index)

        updated_w = tuple(float(checkpoint.weights[i]) - lr * clipped_w[i] for i in range(FEATURE_COUNT))
        updated_b = float(checkpoint.bias) - lr * clipped_b
        max_delta = max(
            [abs(updated_w[i] - checkpoint.weights[i]) for i in range(FEATURE_COUNT)] + [abs(updated_b - checkpoint.bias)]
        )
        digest = compute_weights_digest(updated_w, updated_b, checkpoint.profile_version)
        next_ckpt = RankerCheckpoint(
            f"ckpt-v{checkpoint.profile_version}-s{next_step:04d}-{digest[:8]}",
            checkpoint.profile_version, next_step, updated_w, updated_b, lr, digest, True,
        )
        outcome = WeightUpdateOutcome(
            next_step, lr, raw_norm, clipped_norm, was_clipped,
            checkpoint.weights, checkpoint.bias, updated_w, updated_b, max_delta,
        )
        return outcome, next_ckpt

    def score_and_rank_candidates(
        self,
        gated_items: Sequence[GatedCandidate],
        weights: Sequence[float],
        bias: float,
        top_k: int | None = None,
    ) -> dict[str, tuple[RankedLotScore, ...]]:
        """Score safe non-padding candidates and sort with deterministic tie-breaking."""
        k = self._config.default_top_k if top_k is None else max(1, int(top_k))
        grouped: dict[str, list[tuple[float, GatedCandidate]]] = defaultdict(list)

        for item in gated_items:
            norm = item.normalized
            if norm.is_padding or item.quarantined or item.gated_weight <= 0.0:
                continue
            score = math.fsum(norm.features[i] * float(weights[i]) for i in range(FEATURE_COUNT)) + float(bias)
            grouped[norm.candidate.folio_query_id].append((score, item))

        rankings: dict[str, tuple[RankedLotScore, ...]] = {}
        for qid in sorted(grouped.keys()):
            rows = grouped[qid]
            rows.sort(
                key=lambda p: (
                    -round(p[0], 12),
                    p[1].normalized.candidate.mill_lot_id,
                    p[1].normalized.candidate.archive_shard_id,
                )
            )
            rankings[qid] = tuple(
                RankedLotScore(
                    qid, g.normalized.candidate.mill_lot_id, g.normalized.candidate.archive_shard_id,
                    rank_pos, score_val, g.normalized.candidate.expert_match_score, g.safety_factor, g.downweighted,
                )
                for rank_pos, (score_val, g) in enumerate(rows[:k], start=1)
            )
        return rankings

    def _reduce_gated(
        self,
        items: Sequence[GatedCandidate],
        ckpt: RankerCheckpoint,
        profile_version: int,
        micro_batch_size: int | None,
        use_archive_shards: bool,
    ) -> ReducedGradientResult:
        if use_archive_shards:
            by_shard: dict[str, list[GatedCandidate]] = defaultdict(list)
            for g in items:
                by_shard[g.normalized.candidate.archive_shard_id].append(g)
            partials = [
                self._reducer.accumulate_batch(by_shard[s], ckpt.weights, ckpt.bias, profile_version, s)
                for s in sorted(by_shard)
            ]
            merged = self._reducer.merge_accumulators(partials) if partials else self._reducer.create_accumulator(profile_version)
            return self._reducer.finalize_reduction(merged)
        if micro_batch_size is not None and micro_batch_size > 0:
            partials = [
                self._reducer.accumulate_batch(items[i : i + micro_batch_size], ckpt.weights, ckpt.bias, profile_version, f"mb-{i}")
                for i in range(0, len(items), micro_batch_size)
            ]
            merged = self._reducer.merge_accumulators(partials) if partials else self._reducer.create_accumulator(profile_version)
            return self._reducer.finalize_reduction(merged)
        return self._reducer.reduce_direct(items, ckpt.weights, ckpt.bias, profile_version)

    def _resolve_effective_checkpoint(
        self,
        pinned: RankProfile,
        base_checkpoint: RankerCheckpoint | None,
    ) -> tuple[RankerCheckpoint, bool, str]:
        """Resolve weights for the pinned profile, never silently borrowing another version's weights.

        Returns (checkpoint, weights_verified, resolution_reason). When the caller pins an old
        profile version whose checkpoint no longer exists, the run must still execute so the
        conservation safety review is never skipped, but the weights cannot be shown to belong to
        the pinned version. In that case we fall back to the active checkpoint, mark the result as
        unverified, and downstream commit gating refuses to deliver it as an old-version ranking.
        """
        active = self._db.get_active_checkpoint()
        if base_checkpoint is not None:
            if base_checkpoint.profile_version == pinned.profile_version:
                return base_checkpoint, True, "EXPLICIT_CHECKPOINT"
            return base_checkpoint, False, "EXPLICIT_CHECKPOINT_PROFILE_MISMATCH"

        if active.profile_version == pinned.profile_version:
            return active, True, "ACTIVE_CHECKPOINT"

        try:
            pinned_ckpt = self._db.get_checkpoint_for_profile(pinned.profile_version)
        except ProfileNotFoundError:
            return active, False, "MISSING_PINNED_CHECKPOINT"
        return pinned_ckpt, True, "PINNED_CHECKPOINT"

    def run_batch(
        self,
        *,
        batch_id: str,
        raw_candidates: Sequence[FolioCandidate],
        cutoff_ts: float | None = None,
        profile_version: int | None = None,
        base_checkpoint: RankerCheckpoint | None = None,
        apply_update: bool = True,
        top_k: int | None = None,
        micro_batch_size: int | None = None,
        use_archive_shards: bool = False,
    ) -> PaperRankResult:
        """Execute full intake -> norm -> gate -> reduce -> update -> top-K pipeline."""
        pinned: RankProfile = self._norm.resolve_profile(profile_version=profile_version)
        ckpt, weights_verified, resolution_reason = self._resolve_effective_checkpoint(pinned, base_checkpoint)

        intake_res = self._intake.ingest_candidates(raw_candidates, cutoff_ts=cutoff_ts)
        norm_rep = self._norm.normalize_batch(intake_res.candidates, profile=pinned)
        gate_rep = self._gate.evaluate_batch(norm_rep.items, profile=pinned, batch_id=batch_id)
        reduction = self._reduce_gated(gate_rep.items, ckpt, pinned.profile_version, micro_batch_size, use_archive_shards)
        pre_rankings = self.score_and_rank_candidates(gate_rep.items, ckpt.weights, ckpt.bias, top_k=top_k)

        update_outcome: WeightUpdateOutcome | None = None
        next_ckpt: RankerCheckpoint | None = None
        if apply_update and reduction.active_count > 0 and not gate_rep.verdict.hold_batch and weights_verified:
            update_outcome, next_ckpt = self.apply_gradient_step(ckpt, reduction)
            post_rankings = self.score_and_rank_candidates(gate_rep.items, next_ckpt.weights, next_ckpt.bias, top_k=top_k)
        else:
            post_rankings = pre_rankings

        return PaperRankResult(
            batch_id, pinned.profile_version, ckpt, next_ckpt, intake_res.stats,
            gate_rep.verdict, reduction, update_outcome, pre_rankings, post_rankings, gate_rep.quarantined_records,
            weights_verified, resolution_reason,
        )
