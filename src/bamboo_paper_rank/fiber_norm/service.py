"""Shift-invariant bamboo paper feature scaling with scanner dropout & zero-variance guards."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Iterable, Sequence

from bamboo_paper_rank.archive_db.contracts import FEATURE_NAMES, RankProfile
from bamboo_paper_rank.archive_db.service import ArchiveDbService
from bamboo_paper_rank.folio_intake.contracts import FolioCandidate

from .contracts import (
    FEATURE_COUNT,
    NormalizationReport,
    NormalizedCandidate,
    NormConfig,
)

getcontext().prec = 50


def _is_dropout_value(value: float, sentinels: frozenset[float]) -> bool:
    if not isinstance(value, (int, float)):
        return True
    fval = float(value)
    if not math.isfinite(fval):
        return True
    return any(abs(fval - s) <= 1e-6 for s in sentinels)


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


class FiberNormService:
    """Normalizes rare-book bamboo paper physical/optical features against pinned archive profiles."""

    def __init__(
        self,
        archive_db: ArchiveDbService | None = None,
        config: NormConfig | None = None,
    ) -> None:
        self._archive_db = archive_db
        self._config = config or NormConfig()

    def resolve_profile(
        self,
        profile: RankProfile | None = None,
        profile_version: int | None = None,
    ) -> RankProfile:
        """Resolve an explicit profile or load a pinned/active profile from archive_db."""
        if profile is not None:
            return profile
        if self._archive_db is None:
            raise ValueError("Either an explicit RankProfile or ArchiveDbService must be provided")
        return (
            self._archive_db.get_profile(profile_version)
            if profile_version is not None
            else self._archive_db.get_active_profile()
        )

    def calibrate_profile_stats(
        self,
        candidates: Sequence[FolioCandidate],
        explicit_offsets: tuple[float, ...] | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Compute order-invariant, large-offset shift-invariant (means, scales, offsets)."""
        valid_rows = [
            (cand.raw_feature_tuple(), float(cand.candidate_weight))
            for cand in sorted(candidates, key=lambda c: c.canonical_key())
            if not cand.is_padding_cand and cand.candidate_weight > 0.0
        ]
        if not valid_rows:
            zeros = (0.0,) * FEATURE_COUNT
            return zeros, (1.0,) * FEATURE_COUNT, explicit_offsets or zeros

        means: list[float] = []
        scales: list[float] = []
        offsets: list[float] = []

        for ch in range(FEATURE_COUNT):
            samples = [
                (_dec(feats[ch]), _dec(weight))
                for feats, weight in valid_rows
                if not _is_dropout_value(feats[ch], self._config.dropout_sentinels)
            ]
            if not samples:
                means.append(0.0)
                scales.append(0.0)
                offsets.append(0.0 if explicit_offsets is None else float(explicit_offsets[ch]))
                continue

            anchor = _dec(explicit_offsets[ch]) if explicit_offsets is not None else samples[0][0]
            offsets.append(float(anchor))
            total_w = sum((w for _, w in samples), Decimal(0))
            mean_shifted = sum((w * (v - anchor) for v, w in samples), Decimal(0)) / total_w
            means.append(float(anchor + mean_shifted))

            var_num = sum((w * ((v - anchor) - mean_shifted) ** 2 for v, w in samples), Decimal(0))
            std_dev = math.sqrt(max(0.0, float(var_num / total_w)))
            scales.append(0.0 if std_dev < self._config.variance_floor else std_dev)

        return tuple(means), tuple(scales), tuple(offsets)

    def normalize_candidate(
        self,
        candidate: FolioCandidate,
        profile: RankProfile,
    ) -> NormalizedCandidate:
        """Normalize a single candidate with exact padding zeroing, dropout isolation, and shift safety."""
        if candidate.is_padding_cand or candidate.candidate_weight <= 0.0:
            return NormalizedCandidate(
                candidate, profile.profile_version, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, (), (), True
            )

        raw = candidate.raw_feature_tuple()
        norm_vals: list[float] = []
        dropouts: list[str] = []
        zero_vars: list[str] = []
        clip_lim = self._config.clip_normalized_abs

        for ch in range(FEATURE_COUNT):
            ch_name = FEATURE_NAMES[ch]
            raw_val = raw[ch]
            if _is_dropout_value(raw_val, self._config.dropout_sentinels):
                dropouts.append(ch_name)
                norm_vals.append(0.0)
                continue

            scale = float(profile.feature_scales[ch])
            if not math.isfinite(scale) or abs(scale) < self._config.variance_floor:
                zero_vars.append(ch_name)
                norm_vals.append(0.0)
                continue

            offset = float(profile.feature_offsets[ch]) if ch < len(profile.feature_offsets) else 0.0
            mean = float(profile.feature_means[ch])
            if offset == 0.0 and abs(raw_val) < 1e6 and abs(mean) < 1e6:
                z_val = (float(raw_val) - mean) / scale
            else:
                raw_s = Fraction.from_float(float(raw_val)) - Fraction.from_float(offset)
                mean_s = Fraction.from_float(mean) - Fraction.from_float(offset)
                z_val = float((raw_s - mean_s) / Fraction.from_float(scale))
            if not math.isfinite(z_val):
                z_val = 0.0
            norm_vals.append(max(-clip_lim, min(clip_lim, z_val)))

        return NormalizedCandidate(
            candidate=candidate,
            profile_version=profile.profile_version,
            features=(norm_vals[0], norm_vals[1], norm_vals[2], norm_vals[3], norm_vals[4], norm_vals[5]),
            effective_weight=float(candidate.candidate_weight),
            dropout_channels=tuple(dropouts),
            zero_var_channels=tuple(zero_vars),
            is_padding=False,
        )

    def normalize_batch(
        self,
        candidates: Iterable[FolioCandidate],
        profile: RankProfile | None = None,
        profile_version: int | None = None,
    ) -> NormalizationReport:
        """Normalize an entire batch or micro-batch pinned to a single profile version."""
        pinned = self.resolve_profile(profile=profile, profile_version=profile_version)
        items: list[NormalizedCandidate] = []
        active_count = padding_count = dropout_cand_count = dropout_events = zero_var_hits = 0

        for cand in candidates:
            norm = self.normalize_candidate(cand, pinned)
            items.append(norm)
            if norm.is_padding:
                padding_count += 1
            else:
                active_count += 1
                if norm.dropout_channels:
                    dropout_cand_count += 1
                    dropout_events += len(norm.dropout_channels)
                zero_var_hits += len(norm.zero_var_channels)

        return NormalizationReport(
            pinned.profile_version, tuple(items), active_count, padding_count,
            dropout_cand_count, dropout_events, zero_var_hits,
        )
