"""Exact fixed-point sufficient-statistic reducer ensuring 5-mode numerical equivalence."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Iterable, Sequence

from bamboo_paper_rank.fiber_norm.contracts import FEATURE_COUNT
from bamboo_paper_rank.grain_gate.contracts import GatedCandidate

from .contracts import (
    FIXED_SCALE,
    QuerySufficientStats,
    ReducedGradientResult,
    ShardPartialAccumulator,
)

getcontext().prec = 50
_SCALE_DEC = Decimal(FIXED_SCALE)


def _quantize(value: float) -> int:
    return int(round(value * FIXED_SCALE)) if math.isfinite(value) else 0


def _score_candidate(features: tuple[float, ...], weights: Sequence[float], bias: float) -> float:
    return math.fsum(features[idx] * weights[idx] for idx in range(FEATURE_COUNT)) + float(bias)


class LaidReduceService:
    """Reduces gated bamboo-paper candidates into order- and split-invariant gradients."""

    def __init__(self, pairwise_alpha: float = 0.35) -> None:
        if not (0.0 <= pairwise_alpha <= 1.0):
            raise ValueError("pairwise_alpha must be within [0.0, 1.0]")
        self._pairwise_alpha = float(pairwise_alpha)

    @property
    def pairwise_alpha(self) -> float:
        return self._pairwise_alpha

    def create_accumulator(self, profile_version: int, shard_label: str = "global") -> ShardPartialAccumulator:
        return ShardPartialAccumulator(shard_label=shard_label, profile_version=profile_version)

    def accumulate_candidate(
        self,
        acc: ShardPartialAccumulator,
        gated: GatedCandidate,
        weights: Sequence[float],
        bias: float,
    ) -> None:
        """Fold one gated candidate into exact integer sufficient statistics."""
        norm = gated.normalized
        if norm.profile_version != acc.profile_version:
            raise ValueError(
                f"Profile version mismatch: candidate v{norm.profile_version} vs accumulator v{acc.profile_version}"
            )
        if norm.is_padding:
            acc.total_padding_skipped += 1
            return
        if gated.quarantined or gated.gated_weight <= 0.0:
            acc.total_quarantined_skipped += 1
            return

        cand = norm.candidate
        qid = cand.folio_query_id
        qstat = acc.query_stats.get(qid)
        if qstat is None:
            qstat = QuerySufficientStats(folio_query_id=qid)
            acc.query_stats[qid] = qstat

        w = float(gated.gated_weight)
        feats = norm.features
        score = _score_candidate(feats, weights, bias)
        target = float(cand.expert_match_score)
        residual = score - target

        qstat.active_count += 1
        qstat.q_weight_sum += _quantize(w)
        qstat.q_wr_sum += _quantize(w * residual)
        qstat.q_wrr_sum += _quantize(w * residual * residual)
        qstat.q_wy_sum += _quantize(w * target)
        qstat.q_ws_sum += _quantize(w * score)
        for idx in range(FEATURE_COUNT):
            x_val = feats[idx]
            qstat.q_wx_sum[idx] += _quantize(w * x_val)
            qstat.q_wrx_sum[idx] += _quantize(w * residual * x_val)

    def accumulate_batch(
        self,
        gated_items: Iterable[GatedCandidate],
        weights: Sequence[float],
        bias: float,
        profile_version: int,
        shard_label: str = "batch",
    ) -> ShardPartialAccumulator:
        """Build a partial accumulator over a micro-batch or archive shard."""
        acc = self.create_accumulator(profile_version=profile_version, shard_label=shard_label)
        for item in gated_items:
            self.accumulate_candidate(acc, item, weights, bias)
        return acc

    def merge_accumulators(
        self,
        accumulators: Sequence[ShardPartialAccumulator],
        shard_label: str = "merged",
    ) -> ShardPartialAccumulator:
        """Associatively merge partial shard/micro-batch accumulators in canonical order."""
        if not accumulators:
            raise ValueError("Cannot merge an empty list of accumulators")
        merged = self.create_accumulator(profile_version=accumulators[0].profile_version, shard_label=shard_label)
        for acc in accumulators:
            merged.merge_inplace(acc)
        return merged

    def finalize_reduction(
        self,
        acc: ShardPartialAccumulator,
        pairwise_alpha: float | None = None,
    ) -> ReducedGradientResult:
        """Finalize exact sufficient statistics into canonical gradients, losses, and digest."""
        alpha = self._pairwise_alpha if pairwise_alpha is None else float(pairwise_alpha)
        alpha_dec = Decimal(repr(alpha))
        one_minus_alpha = Decimal(1) - alpha_dec

        sorted_qids = sorted(acc.query_stats.keys())
        total_w_int = sum(acc.query_stats[qid].q_weight_sum for qid in sorted_qids)
        active_count = sum(acc.query_stats[qid].active_count for qid in sorted_qids)

        if total_w_int <= 0 or active_count == 0:
            zeros = (0.0,) * FEATURE_COUNT
            digest = self._build_digest(acc.profile_version, 0, zeros, 0.0, 0.0, 0.0)
            return ReducedGradientResult(
                acc.profile_version, 0, 0, acc.total_padding_skipped, acc.total_quarantined_skipped,
                0.0, zeros, 0.0, 0.0, 0.0, 0.0, 0.0, digest,
            )

        total_w_dec = Decimal(total_w_int) / _SCALE_DEC
        grad_num = [Decimal(0) for _ in range(FEATURE_COUNT)]
        grad_bias_num = point_sq_sum = pair_sq_sum = Decimal(0)

        for qid in sorted_qids:
            qstat = acc.query_stats[qid]
            if qstat.q_weight_sum <= 0 or qstat.active_count <= 0:
                continue
            wq = Decimal(qstat.q_weight_sum) / _SCALE_DEC
            wr = Decimal(qstat.q_wr_sum) / _SCALE_DEC
            wrr = Decimal(qstat.q_wrr_sum) / _SCALE_DEC

            point_sq_sum += wrr
            centered_sq = wrr - (wr * wr) / wq
            pair_sq_sum += centered_sq if centered_sq > Decimal(0) else Decimal(0)
            grad_bias_num += one_minus_alpha * wr
            for idx in range(FEATURE_COUNT):
                wx = Decimal(qstat.q_wx_sum[idx]) / _SCALE_DEC
                wrx = Decimal(qstat.q_wrx_sum[idx]) / _SCALE_DEC
                grad_num[idx] += wrx - alpha_dec * (wr * wx) / wq

        grad_weights = tuple(float(g / total_w_dec) for g in grad_num)
        grad_bias = float(grad_bias_num / total_w_dec)
        point_loss_dec = Decimal("0.5") * point_sq_sum / total_w_dec
        pair_loss_dec = Decimal("0.5") * pair_sq_sum / total_w_dec
        pointwise_loss = float(point_loss_dec)
        pairwise_loss = float(pair_loss_dec)
        total_loss = float(one_minus_alpha * point_loss_dec + alpha_dec * pair_loss_dec)
        weighted_rmse = math.sqrt(max(0.0, float(point_sq_sum / total_w_dec)))

        digest = self._build_digest(
            acc.profile_version, active_count, grad_weights, grad_bias, pointwise_loss, pairwise_loss
        )
        return ReducedGradientResult(
            acc.profile_version, len(sorted_qids), active_count, acc.total_padding_skipped,
            acc.total_quarantined_skipped, float(total_w_dec), grad_weights, grad_bias,
            pointwise_loss, pairwise_loss, total_loss, weighted_rmse, digest,
        )

    def reduce_direct(
        self,
        gated_items: Iterable[GatedCandidate],
        weights: Sequence[float],
        bias: float,
        profile_version: int,
    ) -> ReducedGradientResult:
        """Convenience single-pass reduction for direct batch scoring/training."""
        acc = self.accumulate_batch(gated_items, weights, bias, profile_version, shard_label="direct")
        return self.finalize_reduction(acc)

    def _build_digest(
        self,
        profile_version: int,
        active_count: int,
        grad_weights: tuple[float, ...],
        grad_bias: float,
        pointwise_loss: float,
        pairwise_loss: float,
    ) -> str:
        payload = {
            "profile_version": profile_version,
            "active_count": active_count,
            "grad_weights": [round(g, 11) for g in grad_weights],
            "grad_bias": round(grad_bias, 11),
            "pointwise_loss": round(pointwise_loss, 11),
            "pairwise_loss": round(pairwise_loss, 11),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]
