"""Grade-level affine-invariant feature normalization with policy-version cache invalidation."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from slab_defect_calib.caster_signal_ingest.contracts import NormalizedSlabRecord
from slab_defect_calib.order_free_moments.contracts import GradeMomentSummary
from slab_defect_calib.order_free_moments.service import OrderFreeMomentEngine, merge_grade_summaries
from slab_defect_calib.slab_policy_ledger.contracts import GradePolicyVersion

from .contracts import ChannelScaleProfile, GradeScalerState, ScaledSlabFeatures, ScalerError

NORMAL_IQR_SCALE = 1.3489795003921634


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


class GradeRobustScaler:
    """Maintains policy-bound per-grade feature scalers immune to scale/shift changes and flat channels."""

    def __init__(self, zero_var_tol: float = 1e-12, max_abs_residual: float = 25.0) -> None:
        self._zero_var_tol = float(zero_var_tol)
        self._max_abs_residual = float(max_abs_residual)
        self._moment_engine = OrderFreeMomentEngine()
        self._cache: dict[str, GradeScalerState] = {}
        self._channel_samples: dict[str, dict[str, list[float]]] = {}
        self._invalidation_count = 0

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def _apply_policy_transform(
        self,
        observed: dict[str, float],
        policy: GradePolicyVersion,
    ) -> dict[str, float]:
        transformed: dict[str, float] = {}
        for ch, val in observed.items():
            offset = policy.feature_offsets.get(ch, 0.0)
            scale = policy.feature_scales.get(ch, 1.0)
            transformed[ch] = (val - offset) * scale
        return transformed

    def invalidate_grade(self, grade_code: str) -> bool:
        existed = grade_code in self._cache or grade_code in self._channel_samples
        self._cache.pop(grade_code, None)
        self._channel_samples.pop(grade_code, None)
        if existed:
            self._invalidation_count += 1
        return existed

    def purge_stale(self, active_tokens: dict[str, tuple[str, int, int]]) -> list[str]:
        purged: list[str] = []
        for grade_code, state in list(self._cache.items()):
            expected = active_tokens.get(grade_code)
            if expected is None or state.cache_token() != expected:
                self.invalidate_grade(grade_code)
                purged.append(grade_code)
        return sorted(purged)

    def get_cached_state(self, grade_code: str, policy: GradePolicyVersion) -> GradeScalerState | None:
        state = self._cache.get(grade_code)
        if state is None:
            return None
        if state.cache_token() != policy.cache_token():
            self.invalidate_grade(grade_code)
            return None
        return state

    def _build_profiles(
        self,
        summary: GradeMomentSummary,
        samples_by_channel: dict[str, list[float]],
        policy: GradePolicyVersion,
    ) -> tuple[dict[str, ChannelScaleProfile], tuple[str, ...]]:
        profiles: dict[str, ChannelScaleProfile] = {}
        constants: list[str] = []
        for ch, cm in sorted(summary.channels.items()):
            std = cm.population_std
            is_const = cm.is_constant(self._zero_var_tol)
            vals = sorted(samples_by_channel.get(ch, ()))
            median = _linear_quantile(vals, 0.5) if vals else cm.mean
            q25 = _linear_quantile(vals, 0.25) if vals else cm.mean
            q75 = _linear_quantile(vals, 0.75) if vals else cm.mean
            iqr = max(0.0, q75 - q25)
            if is_const:
                constants.append(ch)
            profiles[ch] = ChannelScaleProfile(
                channel=ch,
                center=cm.mean,
                spread=0.0 if is_const else std,
                robust_median=median,
                robust_iqr=iqr,
                sample_count=cm.count,
                is_constant=is_const,
                policy_scale=policy.feature_scales.get(ch, 1.0),
                policy_offset=policy.feature_offsets.get(ch, 0.0),
            )
        return profiles, tuple(constants)

    def fit_or_update(
        self,
        records: Iterable[NormalizedSlabRecord],
        policy: GradePolicyVersion,
    ) -> GradeScalerState:
        grade_records = [rec for rec in records if rec.grade_code == policy.grade_code]
        existing = self.get_cached_state(policy.grade_code, policy)
        if not grade_records:
            if existing is not None:
                return existing
            empty_summary = GradeMomentSummary(grade_code=policy.grade_code, record_count=0)
            state = GradeScalerState(
                grade_code=policy.grade_code,
                policy_version=policy.version,
                policy_epoch=policy.policy_epoch,
                record_count=0,
                channels={},
                moments=empty_summary,
                constant_channels=(),
            )
            self._cache[policy.grade_code] = state
            self._channel_samples[policy.grade_code] = {}
            return state

        transformed_rows = [self._apply_policy_transform(rec.observed_values, policy) for rec in grade_records]
        chunk_summary = self._moment_engine.summarize_records(policy.grade_code, transformed_rows)

        samples = self._channel_samples.setdefault(policy.grade_code, {})
        for row in transformed_rows:
            for ch, val in row.items():
                samples.setdefault(ch, []).append(val)

        if existing is not None and existing.record_count > 0:
            merged_summary = merge_grade_summaries(existing.moments, chunk_summary)
        else:
            merged_summary = chunk_summary

        profiles, constants = self._build_profiles(merged_summary, samples, policy)
        state = GradeScalerState(
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            record_count=merged_summary.record_count,
            channels=profiles,
            moments=merged_summary,
            constant_channels=constants,
        )
        self._cache[policy.grade_code] = state
        return state

    def transform_record(
        self,
        record: NormalizedSlabRecord,
        policy: GradePolicyVersion,
        state: GradeScalerState | None = None,
    ) -> ScaledSlabFeatures:
        if record.grade_code != policy.grade_code:
            raise ScalerError(
                f"record grade {record.grade_code} does not match policy grade {policy.grade_code}"
            )
        active_state = state if state is not None else self.get_cached_state(policy.grade_code, policy)
        if active_state is None or active_state.cache_token() != policy.cache_token():
            active_state = self.fit_or_update([record], policy)

        transformed = self._apply_policy_transform(record.observed_values, policy)
        z_scores: dict[str, float] = {}
        robust_scores: dict[str, float] = {}
        constant_seen: list[str] = []

        for ch, val in sorted(transformed.items()):
            prof = active_state.channels.get(ch)
            if prof is None or prof.is_constant or prof.spread <= self._zero_var_tol:
                constant_seen.append(ch)
                ref = prof.center if prof is not None else val
                diff = val - ref
                if abs(diff) <= self._zero_var_tol * max(1.0, abs(ref)):
                    z_scores[ch] = 0.0
                    robust_scores[ch] = 0.0
                else:
                    scale_ref = max(1.0, abs(ref))
                    bounded = max(-self._max_abs_residual, min(self._max_abs_residual, diff / scale_ref))
                    z_scores[ch] = bounded
                    robust_scores[ch] = bounded
                continue

            z_val = (val - prof.center) / prof.spread
            z_scores[ch] = max(-self._max_abs_residual, min(self._max_abs_residual, z_val))

            robust_denom = prof.robust_iqr / NORMAL_IQR_SCALE
            if robust_denom > self._zero_var_tol:
                r_val = (val - prof.robust_median) / robust_denom
                robust_scores[ch] = max(-self._max_abs_residual, min(self._max_abs_residual, r_val))
            else:
                robust_scores[ch] = z_scores[ch]

        sq_sum = sum(v * v for v in z_scores.values())
        l2_norm = math.sqrt(sq_sum) if sq_sum > 0.0 else 0.0
        max_abs = max((abs(v) for v in z_scores.values()), default=0.0)

        return ScaledSlabFeatures(
            slab_id=record.slab_id,
            grade_code=record.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            z_scores=z_scores,
            robust_scores=robust_scores,
            constant_channels=tuple(sorted(set(constant_seen) | set(active_state.constant_channels))),
            missing_channels=record.missing_channels,
            stuck_channels=record.stuck_channels,
            feature_norm_l2=l2_norm,
            max_abs_z=max_abs,
            stuck_ratio=record.stuck_ratio,
        )
