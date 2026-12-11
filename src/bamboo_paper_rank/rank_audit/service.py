"""Audit reconciliation, NDCG/RMSE metrics, parity verification, and anomalous batch hold."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

from bamboo_paper_rank.archive_db.service import ArchiveDbService
from bamboo_paper_rank.paper_ranker.contracts import PaperRankResult, RankedLotScore

from .contracts import (
    AuditMetrics,
    AuditPolicy,
    AuditReport,
    CommitAuditOutcome,
    ParityComparison,
)


def _dcg_at_k(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        gain = max(0.0, float(rel))
        total += ((2.0**gain - 1.0) if gain < 15.0 else gain) / math.log2(idx + 1.0)
    return total


def _ndcg_at_k(rows: Sequence[RankedLotScore], k: int) -> float:
    if not rows:
        return 1.0
    actual_rels = [row.expert_match_score for row in rows[:k]]
    ideal_rels = sorted((row.expert_match_score for row in rows), reverse=True)[:k]
    idcg = _dcg_at_k(ideal_rels, k)
    return 1.0 if idcg <= 0.0 else _dcg_at_k(actual_rels, k) / idcg


def _pairwise_concordance(rows: Sequence[RankedLotScore]) -> float:
    concordant = comparable = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            yi, yj = rows[i].expert_match_score, rows[j].expert_match_score
            if abs(yi - yj) <= 1e-9:
                continue
            comparable += 1
            if (yi > yj and rows[i].score >= rows[j].score) or (yj > yi and rows[j].score >= rows[i].score):
                concordant += 1
    return 1.0 if comparable == 0 else concordant / comparable


class RankAuditService:
    """Audits pre/post ranking metrics, checks parity, and gates persistence commits."""

    def __init__(self, archive_db: ArchiveDbService | None = None, policy: AuditPolicy | None = None) -> None:
        self._db = archive_db
        self._policy = policy or AuditPolicy()

    def compute_metrics(self, result: PaperRankResult) -> AuditMetrics:
        """Compute NDCG@K, weighted RMSE, concordance, score drift, and top-1 flip rate."""
        k = self._policy.ndcg_k
        qids = sorted(set(result.pre_rankings) | set(result.post_rankings))
        if not qids:
            return AuditMetrics(1.0, 1.0, result.reduction.weighted_rmse, 1.0, 0.0, 0.0, 0.0)

        pre_ndcgs: list[float] = []
        post_ndcgs: list[float] = []
        concordances: list[float] = []
        drifts: list[float] = []
        top1_flips = 0

        for qid in qids:
            pre_rows = result.pre_rankings.get(qid, ())
            post_rows = result.post_rankings.get(qid, ())
            pre_ndcgs.append(_ndcg_at_k(pre_rows, k))
            post_ndcgs.append(_ndcg_at_k(post_rows, k))
            concordances.append(_pairwise_concordance(post_rows))
            if pre_rows and post_rows and pre_rows[0].mill_lot_id != post_rows[0].mill_lot_id:
                top1_flips += 1
            pre_map = {r.mill_lot_id: r.score for r in pre_rows}
            drifts.extend(abs(r.score - pre_map[r.mill_lot_id]) for r in post_rows if r.mill_lot_id in pre_map)

        return AuditMetrics(
            math.fsum(pre_ndcgs) / len(pre_ndcgs),
            math.fsum(post_ndcgs) / len(post_ndcgs),
            result.reduction.weighted_rmse,
            math.fsum(concordances) / len(concordances),
            max(drifts) if drifts else 0.0,
            (math.fsum(drifts) / len(drifts)) if drifts else 0.0,
            top1_flips / len(qids),
        )

    def build_reconciliation_digest(self, result: PaperRankResult) -> str:
        """Build a canonical SHA-256 reconciliation digest of reduction, weights, and rankings."""
        weights = result.update_outcome.updated_weights if result.update_outcome else result.base_checkpoint.weights
        bias = result.update_outcome.updated_bias if result.update_outcome else result.base_checkpoint.bias
        payload = {
            "profile_version": result.profile_version,
            "reduction_digest": result.reduction.reduction_digest,
            "active_count": result.reduction.active_count,
            "updated_weights": [round(w, 10) for w in weights],
            "updated_bias": round(bias, 10),
            "post_rankings": {
                qid: [(r.mill_lot_id, round(r.score, 9)) for r in rows]
                for qid, rows in sorted(result.post_rankings.items())
            },
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]

    def audit_result(self, result: PaperRankResult) -> AuditReport:
        """Evaluate metrics and hold criteria for a completed ranking run."""
        metrics = self.compute_metrics(result)
        digest = self.build_reconciliation_digest(result)
        reasons: list[str] = []

        if result.safety_verdict.hold_batch:
            reasons.append(result.safety_verdict.verdict_code)
        if not result.weights_verified:
            # Weights could not be proven to belong to the pinned profile version (e.g. the old
            # checkpoint is missing). The safety review still ran, but the rankings must not be
            # delivered as an old-version ranking nor allowed to advance a checkpoint.
            reasons.append("WEIGHTS_UNVERIFIED_FOR_PINNED_PROFILE")
        if result.update_outcome is not None:
            if not math.isfinite(result.update_outcome.raw_grad_norm):
                reasons.append("NON_FINITE_GRADIENT")
            elif result.update_outcome.raw_grad_norm > self._policy.max_raw_grad_norm_ceiling:
                reasons.append("GRADIENT_NORM_CEILING_EXCEEDED")
        if metrics.max_score_drift > self._policy.max_score_drift:
            reasons.append("SCORE_DRIFT_EXCEEDED")
        if not math.isfinite(result.reduction.total_loss):
            reasons.append("NON_FINITE_LOSS")

        hold = bool(reasons)
        status = "HELD" if hold else ("COMMITTED" if result.next_checkpoint is not None else "SCORED_ONLY")
        return AuditReport(result.batch_id, result.profile_version, digest, metrics, hold, tuple(reasons), status)

    def compare_parity(
        self,
        reference: PaperRankResult,
        candidate: PaperRankResult,
        mode_name: str,
    ) -> ParityComparison:
        """Verify numerical, weight, digest, and ranking equivalence against a reference run."""
        grad_diffs = [abs(a - b) for a, b in zip(reference.reduction.grad_weights, candidate.reduction.grad_weights)]
        grad_diffs.append(abs(reference.reduction.grad_bias - candidate.reduction.grad_bias))
        max_grad_diff = max(grad_diffs)

        if reference.update_outcome and candidate.update_outcome:
            w_diffs = [
                abs(a - b)
                for a, b in zip(reference.update_outcome.updated_weights, candidate.update_outcome.updated_weights)
            ]
            w_diffs.append(abs(reference.update_outcome.updated_bias - candidate.update_outcome.updated_bias))
            max_weight_diff = max(w_diffs)
        else:
            max_weight_diff = 0.0

        loss_diff = abs(reference.reduction.total_loss - candidate.reduction.total_loss)
        ranking_match = self._extract_rank_order(reference.post_rankings) == self._extract_rank_order(candidate.post_rankings)
        digest_match = self.build_reconciliation_digest(reference) == self.build_reconciliation_digest(candidate)
        tol = self._policy.parity_abs_tolerance
        passed = (
            max_grad_diff <= tol and max_weight_diff <= tol and loss_diff <= tol and ranking_match and digest_match
        )
        return ParityComparison(mode_name, passed, max_grad_diff, max_weight_diff, loss_diff, ranking_match, digest_match)

    def commit_with_audit(
        self,
        result: PaperRankResult,
        *,
        commit_key: str,
        expected_revision: int | None = None,
    ) -> CommitAuditOutcome:
        """Audit a PaperRankResult and atomically commit or hold it in archive_db."""
        if self._db is None:
            raise ValueError("ArchiveDbService is required to commit audited batches")
        audit = self.audit_result(result)
        summary = {
            "reconciliation_digest": audit.reconciliation_digest,
            "hold_recommended": audit.hold_recommended,
            "hold_reasons": list(audit.hold_reasons),
            "metrics": audit.metrics.to_dict(),
            "active_count": result.reduction.active_count,
            "quarantined_count": len(result.quarantined_records),
            "weights_verified": result.weights_verified,
            "resolution_reason": result.resolution_reason,
        }
        entry, replayed, db_rev = self._db.commit_ranker_update(
            commit_key=commit_key,
            batch_id=result.batch_id,
            profile_version=result.profile_version,
            checkpoint=None if audit.hold_recommended else result.next_checkpoint,
            expected_revision=expected_revision,
            status=audit.status,
            summary=summary,
            quarantined_lots=result.quarantined_records,
        )
        return CommitAuditOutcome(audit, entry, replayed, db_rev)

    def _extract_rank_order(self, rankings: Mapping[str, Sequence[RankedLotScore]]) -> dict[str, list[str]]:
        return {qid: [row.mill_lot_id for row in rows] for qid, rows in sorted(rankings.items())}
