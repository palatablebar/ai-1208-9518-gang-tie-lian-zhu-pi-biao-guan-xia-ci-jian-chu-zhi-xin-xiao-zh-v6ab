"""Unit tests for mill_drift_detector."""

from __future__ import annotations

import math
import unittest

from slab_defect_calib.caster_signal_ingest import CasterSignalIngestor
from slab_defect_calib.mill_drift_detector import (
    DriftError,
    DriftSeverity,
    MillDriftDetector,
    WindowHealth,
)
from slab_defect_calib.score_logit_calibrator import CalibratedSlabScore, OodDiagnostic
from slab_defect_calib.slab_policy_ledger import (
    GradePolicyVersion,
    LabFeedbackRecord,
    PolicyStatus,
)


def _policy(version: int = 1, epoch: int = 1) -> GradePolicyVersion:
    return GradePolicyVersion(
        grade_code="Q355B",
        version=version,
        policy_epoch=epoch,
        status=PolicyStatus.ACTIVE,
        temperature=1.2,
        slope=1.05,
        intercept=-0.3,
        spot_threshold=0.28,
        full_threshold=0.62,
        scrap_threshold=0.88,
    )


def _calibrated(slab_id: str, prob: float, version: int = 1, epoch: int = 1, is_ood: bool = False) -> CalibratedSlabScore:
    return CalibratedSlabScore(
        slab_id=slab_id,
        grade_code="Q355B",
        policy_version=version,
        policy_epoch=epoch,
        raw_logit=0.0,
        adjusted_logit=0.0,
        scaled_logit=0.0,
        uncalibrated_prob=prob,
        calibrated_prob=prob,
        uncertainty_band=0.05,
        class_probs={"clean": 1.0 - prob, "severe_crack": prob},
        ood=OodDiagnostic(
            is_ood=is_ood,
            feature_distance=1.0,
            max_abs_z=1.0,
            stuck_ratio=0.0,
            logit_support_gap=0.0,
            trust_factor=0.95,
        ),
    )


class TestMillDriftDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CasterSignalIngestor()
        self.detector = MillDriftDetector(window_seconds=1000.0, min_effective_samples=6)

    def _populate(self, policy: GradePolicyVersion, probs_with_ts: list[tuple[str, float, float, float]]):
        raws = []
        cals = {}
        for sid, cast_ts, ingest_ts, prob in probs_with_ts:
            raws.append(
                {
                    "slab_id": sid,
                    "heat_id": "HEAT-88",
                    "grade_code": policy.grade_code,
                    "camera_id": "TOP_WIDE",
                    "cast_ts": cast_ts,
                    "ingest_ts": ingest_ts,
                    "raw_logit": 0.0,
                    "features": {"crack_depth_mm": 0.5},
                }
            )
            cals[sid] = _calibrated(sid, prob, version=policy.version, epoch=policy.policy_epoch)
        norms = self.ingestor.ingest_batch(raws).accepted
        self.detector.record_observations(norms, cals, policy)

    def test_empty_and_all_qualified_degenerate_windows_safe(self) -> None:
        pol = _policy()
        empty_report = self.detector.evaluate_causal_window(pol, window_end_ts=5000.0)
        self.assertEqual(empty_report.window_health, WindowHealth.EMPTY)
        self.assertEqual(empty_report.severity, DriftSeverity.DEGENERATE_SAFE)
        self.assertEqual(empty_report.psi_score, 0.0)

        self.detector.set_baseline(pol, [0.08, 0.10, 0.12, 0.09, 0.11, 0.15, 0.07, 0.14])
        all_pass = [(f"PASS-{i}", 2000.0 + i * 20.0, 2001.0 + i * 20.0, 0.06 + 0.01 * i) for i in range(8)]
        self._populate(pol, all_pass)
        report = self.detector.evaluate_causal_window(pol, window_end_ts=2200.0, knowledge_ts=2300.0)
        self.assertEqual(report.window_health, WindowHealth.ALL_QUALIFIED)
        self.assertEqual(report.positive_count, 0)
        self.assertTrue(math.isfinite(report.psi_score))
        self.assertTrue(math.isfinite(report.wasserstein_1d))

    def test_all_defective_shift_triggers_critical_drift(self) -> None:
        pol = _policy()
        self.detector.set_baseline(pol, [0.05, 0.08, 0.10, 0.12, 0.14, 0.09, 0.11, 0.07])
        all_bad = [(f"BAD-{i}", 3000.0 + i * 10.0, 3001.0 + i * 10.0, 0.85 + 0.01 * i) for i in range(8)]
        self._populate(pol, all_bad)
        report = self.detector.evaluate_causal_window(pol, window_end_ts=3200.0, knowledge_ts=3250.0)
        self.assertEqual(report.window_health, WindowHealth.ALL_DEFECTIVE)
        self.assertEqual(report.severity, DriftSeverity.CRITICAL)
        self.assertGreater(report.psi_score, 0.25)

    def test_causal_event_time_prevents_future_leakage(self) -> None:
        pol = _policy()
        self.detector.set_baseline(pol, [0.10] * 8)
        items = [(f"C-{i}", 1000.0 + i * 20.0, 1002.0 + i * 20.0, 0.12) for i in range(8)]
        # Late-arriving observation cast at 1050 but only arriving at 5000
        items.append(("C-LATE", 1050.0, 5000.0, 0.95))
        self._populate(pol, items)

        late_feedbacks = [
            LabFeedbackRecord(
                feedback_id=f"FB-{i}",
                slab_id=f"C-{i}",
                grade_code="Q355B",
                confirmed_defect=True,
                event_ts=1000.0 + i * 20.0,
                arrival_ts=4500.0,
            )
            for i in range(6)
        ]

        # At knowledge_ts=1500, neither C-LATE nor the late lab feedbacks arrived yet
        hist_report = self.detector.evaluate_causal_window(
            pol,
            window_end_ts=1200.0,
            knowledge_ts=1500.0,
            lab_feedbacks=late_feedbacks,
        )
        self.assertEqual(hist_report.sample_count, 8)
        self.assertEqual(hist_report.lab_feedback_count, 0)
        self.assertIsNone(hist_report.lab_confirmed_rate)
        self.assertEqual(hist_report.severity, DriftSeverity.NORMAL)

        # At knowledge_ts=5500, the late feedbacks are now known and reveal severe under-prediction
        later_report = self.detector.evaluate_causal_window(
            pol,
            window_end_ts=1200.0,
            knowledge_ts=5500.0,
            lab_feedbacks=late_feedbacks,
        )
        self.assertEqual(later_report.sample_count, 9)
        self.assertEqual(later_report.lab_feedback_count, 6)
        self.assertAlmostEqual(later_report.lab_confirmed_rate or 0.0, 1.0, places=6)
        self.assertEqual(later_report.severity, DriftSeverity.CRITICAL)

    def test_retroactive_feedback_withdrawal_recomputes_window(self) -> None:
        pol = _policy()
        self.detector.set_baseline(pol, [0.10] * 8)
        items = [(f"R-{i}", 1000.0 + i * 15.0, 1005.0 + i * 15.0, 0.12) for i in range(8)]
        self._populate(pol, items)

        # Two false-alarm lab feedbacks later retracted at ts=4000
        feedbacks = [
            LabFeedbackRecord(
                feedback_id="FB-ERR-1",
                slab_id="R-0",
                grade_code="Q355B",
                confirmed_defect=True,
                event_ts=1000.0,
                arrival_ts=2000.0,
                retracted_at=4000.0,
            ),
            LabFeedbackRecord(
                feedback_id="FB-ERR-2",
                slab_id="R-1",
                grade_code="Q355B",
                confirmed_defect=True,
                event_ts=1015.0,
                arrival_ts=2000.0,
                retracted_at=4000.0,
            ),
            LabFeedbackRecord(
                feedback_id="FB-VALID-3",
                slab_id="R-2",
                grade_code="Q355B",
                confirmed_defect=False,
                event_ts=1030.0,
                arrival_ts=2000.0,
                retracted_at=None,
            ),
        ]

        before_retract = self.detector.evaluate_causal_window(
            pol,
            window_end_ts=1200.0,
            knowledge_ts=3000.0,
            lab_feedbacks=feedbacks,
        )
        self.assertEqual(before_retract.lab_feedback_count, 3)
        self.assertGreater(before_retract.lab_confirmed_rate or 0.0, 0.6)

        after_retract = self.detector.evaluate_causal_window(
            pol,
            window_end_ts=1200.0,
            knowledge_ts=4500.0,
            lab_feedbacks=feedbacks,
        )
        self.assertEqual(after_retract.lab_feedback_count, 1)
        self.assertAlmostEqual(after_retract.lab_confirmed_rate or 0.0, 0.0, places=6)
        self.assertLess(after_retract.rate_delta, before_retract.rate_delta)

    def test_policy_epoch_change_purges_stale_baseline_and_entries(self) -> None:
        pol_e1 = _policy(version=1, epoch=1)
        pol_e2 = _policy(version=1, epoch=2)
        self.detector.set_baseline(pol_e1, [0.1] * 6)
        self._populate(pol_e1, [(f"P-{i}", 1000.0 + i, 1001.0 + i, 0.15) for i in range(6)])

        self.assertIsNotNone(self.detector.get_baseline("Q355B", pol_e1))
        self.assertIsNone(self.detector.get_baseline("Q355B", pol_e2))
        self.assertGreaterEqual(self.detector.invalidation_count, 1)

        report_e2 = self.detector.evaluate_causal_window(pol_e2, window_end_ts=1200.0)
        self.assertEqual(report_e2.sample_count, 0)
        self.assertEqual(report_e2.window_health, WindowHealth.EMPTY)

    def test_invalid_drift_thresholds_raise_error(self) -> None:
        with self.assertRaises(DriftError):
            MillDriftDetector(window_seconds=0.0)
        with self.assertRaises(DriftError):
            MillDriftDetector(warning_psi=0.3, critical_psi=0.2)


if __name__ == "__main__":
    unittest.main()
