"""Unit tests for scarfing_grade_arbiter."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from slab_defect_calib.coordinator import SlabCalibrationPipeline
from slab_defect_calib.grade_robust_scaler import ScaledSlabFeatures
from slab_defect_calib.mill_drift_detector import DriftSeverity, HeatDriftReport, WindowHealth
from slab_defect_calib.scarfing_grade_arbiter import (
    ArbiterCostProfile,
    ScarfingAction,
    ScarfingGradeArbiter,
)
from slab_defect_calib.score_logit_calibrator import CalibratedSlabScore, OodDiagnostic
from slab_defect_calib.slab_policy_ledger import (
    GradePolicyVersion,
    PolicyPublishRequest,
    SlabPolicyLedger,
)


def _scaled(slab_id: str, pol: GradePolicyVersion) -> ScaledSlabFeatures:
    return ScaledSlabFeatures(
        slab_id=slab_id,
        grade_code=pol.grade_code,
        policy_version=pol.version,
        policy_epoch=pol.policy_epoch,
        z_scores={"crack_depth_mm": 0.5},
        robust_scores={"crack_depth_mm": 0.5},
        constant_channels=(),
        missing_channels=(),
        stuck_channels=(),
        feature_norm_l2=0.5,
        max_abs_z=0.5,
        stuck_ratio=0.0,
    )


def _calibrated(
    slab_id: str,
    pol: GradePolicyVersion,
    prob: float,
    is_ood: bool = False,
    severe_prob: float | None = None,
) -> CalibratedSlabScore:
    sev = prob * 0.6 if severe_prob is None else severe_prob
    return CalibratedSlabScore(
        slab_id=slab_id,
        grade_code=pol.grade_code,
        policy_version=pol.version,
        policy_epoch=pol.policy_epoch,
        raw_logit=0.0,
        adjusted_logit=0.0,
        scaled_logit=0.0,
        uncalibrated_prob=prob,
        calibrated_prob=prob,
        uncertainty_band=0.05 if not is_ood else 0.35,
        class_probs={"clean": max(0.0, 1.0 - prob), "severe_crack": sev},
        ood=OodDiagnostic(
            is_ood=is_ood,
            feature_distance=9.0 if is_ood else 0.6,
            max_abs_z=8.5 if is_ood else 0.6,
            stuck_ratio=0.5 if is_ood else 0.0,
            logit_support_gap=0.0,
            trust_factor=0.3 if is_ood else 0.96,
            reasons=("channel_z_out_of_support",) if is_ood else (),
        ),
    )


class TestScarfingGradeArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ledger = SlabPolicyLedger(Path(self._tmp.name) / "arbiter.db")
        self.policy = self.ledger.publish_policy(
            PolicyPublishRequest(
                grade_code="Q355B",
                expected_version=0,
                temperature=1.2,
                slope=1.05,
                intercept=-0.3,
                spot_threshold=0.28,
                full_threshold=0.62,
                scrap_threshold=0.88,
            )
        )
        self.arbiter = ScarfingGradeArbiter(self.ledger, ArbiterCostProfile())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ood_slab_never_direct_hot_charged(self) -> None:
        pol = self.policy
        # Even when calibrated probability appears tiny (0.04), OOD must block DIRECT_HOT_CHARGE
        decision = self.arbiter.arbitrate(
            slab_id="SLAB-OOD-1",
            heat_id="HEAT-10",
            defect_class="clean",
            payload_digest="dig-ood-1",
            scaled=_scaled("SLAB-OOD-1", pol),
            calibrated=_calibrated("SLAB-OOD-1", pol, prob=0.04, is_ood=True),
            policy=pol,
        )
        self.assertEqual(decision.action, ScarfingAction.HOLD_METALLURGY_REVIEW)
        self.assertNotEqual(decision.action, ScarfingAction.DIRECT_HOT_CHARGE)
        self.assertIn("ood_blocks_direct_hot_charge", decision.rationale)

    def test_monotonic_disposition_tiers_by_calibrated_probability(self) -> None:
        pol = self.policy
        d_clean = self.arbiter.arbitrate(
            "S-CLEAN", "H-1", "clean", "d1", _scaled("S-CLEAN", pol), _calibrated("S-CLEAN", pol, 0.08), pol
        )
        d_spot = self.arbiter.arbitrate(
            "S-SPOT", "H-1", "scale_pit", "d2", _scaled("S-SPOT", pol), _calibrated("S-SPOT", pol, 0.36), pol
        )
        d_full = self.arbiter.arbitrate(
            "S-FULL", "H-1", "longitudinal_crack", "d3", _scaled("S-FULL", pol), _calibrated("S-FULL", pol, 0.72), pol
        )
        d_scrap = self.arbiter.arbitrate(
            "S-SCRAP", "H-1", "longitudinal_crack", "d4", _scaled("S-SCRAP", pol), _calibrated("S-SCRAP", pol, 0.93), pol
        )
        self.assertEqual(d_clean.action, ScarfingAction.DIRECT_HOT_CHARGE)
        self.assertEqual(d_spot.action, ScarfingAction.SPOT_SCARF)
        self.assertEqual(d_full.action, ScarfingAction.FULL_SURFACE_SCARF)
        self.assertEqual(d_scrap.action, ScarfingAction.SCRAP_DOWNGRADE)

    def test_critical_drift_tightens_thresholds_conservatively(self) -> None:
        pol = self.policy
        drift_crit = HeatDriftReport(
            grade_code="Q355B",
            policy_version=pol.version,
            policy_epoch=pol.policy_epoch,
            window_start_ts=0.0,
            window_end_ts=1000.0,
            knowledge_ts=1000.0,
            sample_count=12,
            positive_count=10,
            negative_count=2,
            ood_count=0,
            lab_feedback_count=0,
            lab_confirmed_rate=None,
            predicted_mean_prob=0.7,
            psi_score=0.4,
            wasserstein_1d=0.3,
            rate_delta=0.4,
            severity=DriftSeverity.CRITICAL,
            window_health=WindowHealth.HEALTHY,
        )
        # Probability 0.22 is below normal spot_threshold (0.28), but above critical-tightened (0.18)
        d_normal = self.arbiter.arbitrate(
            "S-DRIFT", "H-2", "scale_pit", "dg1", _scaled("S-DRIFT", pol), _calibrated("S-DRIFT", pol, 0.22), pol
        )
        d_crit = self.arbiter.arbitrate(
            "S-DRIFT", "H-2", "scale_pit", "dg1", _scaled("S-DRIFT", pol), _calibrated("S-DRIFT", pol, 0.22), pol, drift_report=drift_crit
        )
        self.assertEqual(d_normal.action, ScarfingAction.DIRECT_HOT_CHARGE)
        self.assertEqual(d_crit.action, ScarfingAction.SPOT_SCARF)
        self.assertLess(d_crit.effective_spot_threshold, d_normal.effective_spot_threshold)

    def test_idempotent_decision_replay_does_not_duplicate_ledger_rows(self) -> None:
        pol = self.policy
        first = self.arbiter.arbitrate(
            "S-IDEM", "H-3", "clean", "dig-xyz", _scaled("S-IDEM", pol), _calibrated("S-IDEM", pol, 0.12), pol
        )
        second = self.arbiter.arbitrate(
            "S-IDEM", "H-3", "clean", "dig-xyz", _scaled("S-IDEM", pol), _calibrated("S-IDEM", pol, 0.12), pol
        )
        self.assertTrue(first.persisted_new)
        self.assertFalse(second.persisted_new)
        self.assertEqual(first.idempotency_key, second.idempotency_key)
        rows = self.ledger.query_decisions(slab_id="S-IDEM")
        self.assertEqual(len(rows), 1)

    def test_policy_rollback_invalidates_stale_caches_and_recomputes(self) -> None:
        with tempfile.TemporaryDirectory() as pipe_dir:
            pipeline = SlabCalibrationPipeline(data_dir=pipe_dir)
            sample = [
                {
                    "slab_id": f"SLAB-RB-{i}",
                    "heat_id": "HEAT-RB",
                    "grade_code": "Q355B",
                    "camera_id": "TOP_WIDE",
                    "cast_ts": 2000.0 + i * 10.0,
                    "raw_logit": -0.5 + 0.12 * i,
                    "features": {
                        "crack_depth_mm": 0.4 + 0.2 * i,
                        "crack_length_mm": 25.0 + 10.0 * i,
                        "slab_temp_c": 955.0 + i,
                        "scale_thickness_um": 45.0 + i,
                        "illumination_lux": 14000.0 + 100.0 * i,
                    },
                    "defect_class": "scale_pit",
                }
                for i in range(8)
            ]
            res_v1 = pipeline.evaluate_batch(sample)
            v1_pol = pipeline.ledger.get_active_policy("Q355B")

            # Publish aggressive v2 policy that pushes borderline slabs into scarfing
            pipeline.publish_policy(
                PolicyPublishRequest(
                    grade_code="Q355B",
                    expected_version=v1_pol.version,
                    temperature=0.8,
                    slope=1.8,
                    intercept=0.8,
                    spot_threshold=0.15,
                    full_threshold=0.40,
                    scrap_threshold=0.75,
                    note="tight v2",
                )
            )
            self.assertIsNone(pipeline.scaler.get_cached_state("Q355B", v1_pol))
            res_v2 = pipeline.evaluate_batch(sample)

            # Rollback back to v1 -> epoch bumps and stale v2 caches must be discarded
            rb = pipeline.rollback_policy("Q355B", target_version=v1_pol.version, reason="too many false scarfs")
            self.assertEqual(rb["policy"]["version"], v1_pol.version)
            self.assertGreater(rb["policy"]["policy_epoch"], v1_pol.policy_epoch)
            self.assertTrue(rb["cache_invalidation"]["scaler_invalidated"])
            self.assertTrue(rb["cache_invalidation"]["drift_invalidated"])

            res_after_rb = pipeline.evaluate_batch(sample)
            probs_v1 = {d["slab_id"]: d["calibrated_prob"] for d in res_v1["decisions"]}
            probs_v2 = {d["slab_id"]: d["calibrated_prob"] for d in res_v2["decisions"]}
            probs_rb = {d["slab_id"]: d["calibrated_prob"] for d in res_after_rb["decisions"]}

            self.assertNotAlmostEqual(probs_v1["SLAB-RB-3"], probs_v2["SLAB-RB-3"], places=3)
            self.assertAlmostEqual(probs_v1["SLAB-RB-3"], probs_rb["SLAB-RB-3"], places=6)

    def test_mismatched_policy_epoch_rejected_by_arbiter(self) -> None:
        pol = self.policy
        stale_cal = _calibrated("S-STALE", pol, prob=0.2)
        newer_pol = self.ledger.publish_policy(
            PolicyPublishRequest(
                grade_code="Q355B",
                expected_version=pol.version,
                temperature=1.1,
                slope=1.1,
                intercept=-0.2,
                spot_threshold=0.25,
                full_threshold=0.55,
                scrap_threshold=0.85,
            )
        )
        with self.assertRaises(ValueError):
            self.arbiter.arbitrate(
                "S-STALE", "H-9", "clean", "dig-s", _scaled("S-STALE", newer_pol), stale_cal, newer_pol
            )


if __name__ == "__main__":
    unittest.main()
