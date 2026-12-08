"""Numerically stable probability calibration, multi-class severity scoring, and OOD gating."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from slab_defect_calib.camera_bias_debiaser.contracts import DebiasedSlabScore, GradePriorEstimate
from slab_defect_calib.grade_robust_scaler.contracts import ScaledSlabFeatures
from slab_defect_calib.slab_policy_ledger.contracts import GradePolicyVersion

from .contracts import (
    CalibratedSlabScore,
    CalibrationCurveSummary,
    CalibrationError,
    OodDiagnostic,
)


def stable_sigmoid(z: float) -> float:
    val = float(z)
    if not math.isfinite(val):
        raise CalibrationError(f"logit must be finite, got {z!r}")
    if val >= 700.0:
        return 1.0
    if val <= -700.0:
        return 0.0
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    exp_z = math.exp(val)
    return exp_z / (1.0 + exp_z)


def stable_log_sigmoid(z: float) -> float:
    val = float(z)
    if not math.isfinite(val):
        raise CalibrationError(f"logit must be finite, got {z!r}")
    if val >= 700.0:
        return 0.0
    if val <= -700.0:
        return val
    if val >= 0.0:
        return -math.log1p(math.exp(-val))
    return val - math.log1p(math.exp(val))


def stable_log_sum_exp(values: Sequence[float]) -> float:
    if not values:
        raise CalibrationError("values must be non-empty")
    nums = [float(v) for v in values]
    if any(not math.isfinite(v) for v in nums):
        raise CalibrationError("all values must be finite")
    peak = max(nums)
    shifted_sum = sum(math.exp(v - peak) for v in nums if (v - peak) > -745.0)
    return peak + math.log(shifted_sum)


def stable_softmax(logits: Mapping[str, float]) -> dict[str, float]:
    if not logits:
        raise CalibrationError("logits mapping must be non-empty")
    keys = sorted(logits.keys())
    vals = [float(logits[k]) for k in keys]
    normalizer = stable_log_sum_exp(vals)
    probs: dict[str, float] = {}
    for k, v in zip(keys, vals):
        diff = v - normalizer
        probs[k] = 0.0 if diff <= -745.0 else math.exp(diff)
    total = sum(probs.values())
    if total > 0.0:
        probs = {k: p / total for k, p in probs.items()}
    return probs


def _enforce_monotonic(rates: list[float], weights: list[int]) -> list[float]:
    blocks: list[list[float]] = []
    for rate, weight in zip(rates, weights):
        blocks.append([rate * weight, float(weight), 1.0])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[0] / prev[1]) > (curr[0] / curr[1]):
                merged = [prev[0] + curr[0], prev[1] + curr[1], prev[2] + curr[2]]
                blocks.pop()
                blocks[-1] = merged
            else:
                break
    expanded: list[float] = []
    for weighted_sum, total_w, count_bins in blocks:
        avg = max(0.0, min(1.0, weighted_sum / total_w))
        expanded.extend([avg] * int(count_bins))
    return expanded


class ScoreLogitCalibrator:
    """Policy-bound probability calibrator with extreme-score stability and OOD rejection."""

    def __init__(
        self,
        ood_z_threshold: float = 5.5,
        ood_stuck_ratio_threshold: float = 0.4,
        ood_logit_support_gap: float = 18.0,
    ) -> None:
        self._ood_z_threshold = float(ood_z_threshold)
        self._ood_stuck_ratio = float(ood_stuck_ratio_threshold)
        self._ood_logit_gap = float(ood_logit_support_gap)
        self._curve_cache: dict[str, CalibrationCurveSummary] = {}
        self._invalidation_count = 0

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_grade(self, grade_code: str) -> bool:
        existed = grade_code in self._curve_cache
        self._curve_cache.pop(grade_code, None)
        if existed:
            self._invalidation_count += 1
        return existed

    def purge_stale(self, active_tokens: Mapping[str, tuple[str, int, int]]) -> list[str]:
        purged: list[str] = []
        for grade_code, curve in list(self._curve_cache.items()):
            expected = active_tokens.get(grade_code)
            if expected is None or curve.cache_token() != expected:
                self.invalidate_grade(grade_code)
                purged.append(grade_code)
        return sorted(purged)

    def get_curve(self, grade_code: str, policy: GradePolicyVersion) -> CalibrationCurveSummary | None:
        curve = self._curve_cache.get(grade_code)
        if curve is None:
            return None
        if curve.cache_token() != policy.cache_token():
            self.invalidate_grade(grade_code)
            return None
        return curve

    def fit_reliability_curve(
        self,
        policy: GradePolicyVersion,
        adjusted_logits: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 8,
    ) -> CalibrationCurveSummary:
        if len(adjusted_logits) != len(labels):
            raise CalibrationError("adjusted_logits and labels must have the same length")
        if not adjusted_logits:
            raise CalibrationError("cannot fit reliability curve on empty data")

        probs = [
            stable_sigmoid((policy.slope * float(z) + policy.intercept) / policy.temperature)
            for z in adjusted_logits
        ]
        ys = [1.0 if int(y) > 0 else 0.0 for y in labels]
        edges = [i / num_bins for i in range(num_bins + 1)]
        bin_sums = [0.0] * num_bins
        bin_conf_sums = [0.0] * num_bins
        bin_counts = [0] * num_bins

        brier_total = 0.0
        for p, y in zip(probs, ys):
            brier_total += (p - y) * (p - y)
            idx = min(num_bins - 1, int(p * num_bins))
            bin_sums[idx] += y
            bin_conf_sums[idx] += p
            bin_counts[idx] += 1

        raw_rates: list[float] = []
        weights: list[int] = []
        ece = 0.0
        n_total = len(probs)
        for i in range(num_bins):
            midpoint = (edges[i] + edges[i + 1]) * 0.5
            if bin_counts[i] == 0:
                raw_rates.append(midpoint)
                weights.append(1)
            else:
                emp_rate = bin_sums[i] / bin_counts[i]
                avg_conf = bin_conf_sums[i] / bin_counts[i]
                ece += (bin_counts[i] / n_total) * abs(emp_rate - avg_conf)
                raw_rates.append(emp_rate)
                weights.append(bin_counts[i])

        mono_rates = _enforce_monotonic(raw_rates, weights)
        summary = CalibrationCurveSummary(
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            bin_edges=tuple(edges),
            bin_rates=tuple(mono_rates),
            ece=ece,
            brier_score=brier_total / n_total,
            sample_count=n_total,
        )
        self._curve_cache[policy.grade_code] = summary
        return summary

    def _apply_curve_lookup(self, base_prob: float, curve: CalibrationCurveSummary) -> float:
        num_bins = len(curve.bin_rates)
        if num_bins == 0:
            return base_prob
        idx = min(num_bins - 1, max(0, int(base_prob * num_bins)))
        bin_rate = curve.bin_rates[idx]
        blend_w = min(0.55, curve.sample_count / (curve.sample_count + 24.0))
        return max(0.0, min(1.0, (1.0 - blend_w) * base_prob + blend_w * bin_rate))

    def _evaluate_ood(
        self,
        scaled: ScaledSlabFeatures,
        debiased: DebiasedSlabScore,
    ) -> OodDiagnostic:
        reasons: list[str] = []
        l2_limit = self._ood_z_threshold * 1.45
        if scaled.max_abs_z >= self._ood_z_threshold:
            reasons.append("channel_z_out_of_support")
        if scaled.feature_norm_l2 >= l2_limit:
            reasons.append("feature_norm_out_of_support")
        if scaled.stuck_ratio >= self._ood_stuck_ratio:
            reasons.append("sensor_stuck_ratio_exceeded")

        abs_raw = abs(debiased.raw_logit)
        support_gap = max(0.0, abs_raw - self._ood_logit_gap)
        if abs_raw >= self._ood_logit_gap and (
            scaled.feature_norm_l2 >= self._ood_z_threshold * 0.65
            or scaled.stuck_ratio > 0.0
            or len(scaled.missing_channels) >= 2
        ):
            reasons.append("extreme_logit_support_mismatch")

        is_ood = len(reasons) > 0
        penalty = min(
            0.85,
            0.12 * max(0.0, scaled.max_abs_z - 3.0)
            + 0.65 * scaled.stuck_ratio
            + (0.25 if support_gap > 0.0 and is_ood else 0.0),
        )
        trust = max(0.05, 1.0 - penalty)
        if is_ood:
            trust = min(trust, 0.45)

        return OodDiagnostic(
            is_ood=is_ood,
            feature_distance=scaled.feature_norm_l2,
            max_abs_z=scaled.max_abs_z,
            stuck_ratio=scaled.stuck_ratio,
            logit_support_gap=support_gap,
            trust_factor=trust,
            reasons=tuple(reasons),
        )

    def calibrate_slab(
        self,
        scaled: ScaledSlabFeatures,
        debiased: DebiasedSlabScore,
        policy: GradePolicyVersion,
        prior: GradePriorEstimate | None = None,
    ) -> CalibratedSlabScore:
        if scaled.grade_code != policy.grade_code or debiased.grade_code != policy.grade_code:
            raise CalibrationError("grade_code mismatch across scaler, debiaser, and policy")

        uncalibrated = stable_sigmoid(debiased.raw_logit)
        scaled_logit = (policy.slope * debiased.adjusted_logit + policy.intercept) / policy.temperature
        base_prob = stable_sigmoid(scaled_logit)

        curve = self.get_curve(policy.grade_code, policy)
        calibrated = self._apply_curve_lookup(base_prob, curve) if curve is not None else base_prob

        ood = self._evaluate_ood(scaled, debiased)
        if ood.is_ood:
            anchor_prob = prior.shrunk_defect_rate if prior is not None else 0.5
            # Dampen overconfident extremes under OOD while retaining directional signal
            calibrated = ood.trust_factor * calibrated + (1.0 - ood.trust_factor) * max(0.35, anchor_prob)

        calibrated = max(0.0, min(1.0, calibrated))
        uncertainty = min(0.5, 0.04 + 0.35 * (1.0 - ood.trust_factor) + 0.15 * scaled.stuck_ratio)

        severity_logits = {
            "clean": -scaled_logit,
            "minor_scale": -0.35 * abs(scaled_logit) - 0.6,
            "surface_crack": 0.75 * scaled_logit - 0.25,
            "severe_crack": 1.15 * scaled_logit - 1.4,
        }
        class_probs = stable_softmax(severity_logits)

        return CalibratedSlabScore(
            slab_id=scaled.slab_id,
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            raw_logit=debiased.raw_logit,
            adjusted_logit=debiased.adjusted_logit,
            scaled_logit=scaled_logit,
            uncalibrated_prob=uncalibrated,
            calibrated_prob=calibrated,
            uncertainty_band=uncertainty,
            class_probs=class_probs,
            ood=ood,
        )
