"""Unit tests for score_logit_calibrator."""

from __future__ import annotations

import math
import unittest

from slab_defect_calib.camera_bias_debiaser import DebiasedSlabScore
from slab_defect_calib.grade_robust_scaler import ScaledSlabFeatures
from slab_defect_calib.score_logit_calibrator import (
    CalibrationError,
    ScoreLogitCalibrator,
    stable_log_sigmoid,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)
from slab_defect_calib.slab_policy_ledger import GradePolicyVersion, PolicyStatus


def _policy(version: int = 1, epoch: int = 1, temperature: float = 1.2) -> GradePolicyVersion:
    return GradePolicyVersion(
        grade_code="Q355B",
        version=version,
        policy_epoch=epoch,
        status=PolicyStatus.ACTIVE,
        temperature=temperature,
        slope=1.1,
        intercept=-0.25,
        spot_threshold=0.28,
        full_threshold=0.62,
        scrap_threshold=0.88,
    )


def _scaled(
    slab_id: str = "S-1",
    max_abs_z: float = 1.2,
    l2: float = 1.8,
    stuck_ratio: float = 0.0,
    missing: tuple[str, ...] = (),
    version: int = 1,
    epoch: int = 1,
) -> ScaledSlabFeatures:
    return ScaledSlabFeatures(
        slab_id=slab_id,
        grade_code="Q355B",
        policy_version=version,
        policy_epoch=epoch,
        z_scores={"crack_depth_mm": max_abs_z},
        robust_scores={"crack_depth_mm": max_abs_z},
        constant_channels=(),
        missing_channels=missing,
        stuck_channels=("scale_thickness_um",) if stuck_ratio > 0 else (),
        feature_norm_l2=l2,
        max_abs_z=max_abs_z,
        stuck_ratio=stuck_ratio,
    )


def _debiased(slab_id: str = "S-1", raw_logit: float = 0.5, adjusted_logit: float | None = None) -> DebiasedSlabScore:
    adj = raw_logit if adjusted_logit is None else adjusted_logit
    return DebiasedSlabScore(
        slab_id=slab_id,
        grade_code="Q355B",
        camera_id="TOP_WIDE",
        raw_logit=raw_logit,
        propensity=0.9,
        sample_weight=1.0,
        camera_offset_correction=0.0,
        grade_shrinkage_shift=0.0,
        adjusted_logit=adj,
    )


class TestScoreLogitCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self.calibrator = ScoreLogitCalibrator()

    def test_extreme_logit_stability_no_overflow_or_nan(self) -> None:
        pol = _policy()
        for extreme in (-1e6, -1500.0, -705.0, 0.0, 705.0, 1500.0, 1e6):
            p = stable_sigmoid(extreme)
            lp = stable_log_sigmoid(extreme)
            self.assertTrue(math.isfinite(p))
            self.assertTrue(0.0 <= p <= 1.0)
            self.assertTrue(math.isfinite(lp))
            self.assertLessEqual(lp, 0.0)

            res = self.calibrator.calibrate_slab(_scaled(), _debiased(raw_logit=extreme), pol)
            self.assertTrue(math.isfinite(res.calibrated_prob))
            self.assertTrue(0.0 <= res.calibrated_prob <= 1.0)
            self.assertAlmostEqual(sum(res.class_probs.values()), 1.0, places=9)

    def test_multiclass_softmax_extreme_offsets(self) -> None:
        lse_hi = stable_log_sum_exp([1000.0, 1001.0, 999.0])
        lse_lo = stable_log_sum_exp([-1000.0, -1001.0, -999.0])
        self.assertTrue(math.isfinite(lse_hi))
        self.assertTrue(math.isfinite(lse_lo))
        self.assertAlmostEqual(lse_hi - 1000.0, lse_lo + 1000.0, places=9)

        probs = stable_softmax({"clean": 1000.0, "surface_crack": 1001.0, "severe_crack": -1000.0})
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
        self.assertGreater(probs["surface_crack"], probs["clean"])
        self.assertEqual(probs["severe_crack"], 0.0)

    def test_ood_anomaly_flagged_despite_confident_raw_logit(self) -> None:
        pol = _policy()
        # High-confidence raw logit claiming clean (-45.0), yet features far outside support and stuck sensors
        ood_scaled = _scaled(max_abs_z=9.5, l2=11.0, stuck_ratio=0.6)
        res = self.calibrator.calibrate_slab(ood_scaled, _debiased(raw_logit=-45.0), pol)
        self.assertTrue(res.ood.is_ood)
        self.assertIn("channel_z_out_of_support", res.ood.reasons)
        self.assertIn("sensor_stuck_ratio_exceeded", res.ood.reasons)
        self.assertLess(res.ood.trust_factor, 0.5)
        self.assertGreater(res.calibrated_prob, 0.15)

    def test_reliability_curve_monotonic_and_policy_epoch_bound(self) -> None:
        pol_e1 = _policy(version=1, epoch=1)
        pol_e2 = _policy(version=1, epoch=2)
        logits = [-3.0, -2.0, -1.0, -0.2, 0.4, 1.0, 2.0, 3.0] * 4
        labels = [0, 0, 0, 1, 0, 1, 1, 1] * 4

        curve = self.calibrator.fit_reliability_curve(pol_e1, logits, labels, num_bins=6)
        for left, right in zip(curve.bin_rates, curve.bin_rates[1:]):
            self.assertLessEqual(left, right + 1e-12)
        self.assertIsNotNone(self.calibrator.get_curve("Q355B", pol_e1))
        self.assertIsNone(self.calibrator.get_curve("Q355B", pol_e2))
        self.assertGreaterEqual(self.calibrator.invalidation_count, 1)

    def test_in_distribution_calibrated_probability_monotonic_in_logit(self) -> None:
        pol = _policy()
        normal_scaled = _scaled(max_abs_z=0.9, l2=1.1, stuck_ratio=0.0)
        p_low = self.calibrator.calibrate_slab(normal_scaled, _debiased(raw_logit=-2.5), pol)
        p_mid = self.calibrator.calibrate_slab(normal_scaled, _debiased(raw_logit=0.2), pol)
        p_high = self.calibrator.calibrate_slab(normal_scaled, _debiased(raw_logit=3.0), pol)
        self.assertFalse(p_low.ood.is_ood)
        self.assertLess(p_low.calibrated_prob, p_mid.calibrated_prob)
        self.assertLess(p_mid.calibrated_prob, p_high.calibrated_prob)

    def test_invalid_inputs_raise_calibration_error(self) -> None:
        with self.assertRaises(CalibrationError):
            stable_sigmoid(math.nan)
        with self.assertRaises(CalibrationError):
            stable_log_sum_exp([])
        with self.assertRaises(CalibrationError):
            self.calibrator.fit_reliability_curve(_policy(), [0.1, 0.2], [0])


if __name__ == "__main__":
    unittest.main()
