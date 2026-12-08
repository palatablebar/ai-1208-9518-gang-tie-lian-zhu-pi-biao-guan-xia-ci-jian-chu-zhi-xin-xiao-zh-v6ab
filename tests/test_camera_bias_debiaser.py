"""Unit tests for camera_bias_debiaser."""

from __future__ import annotations

import math
import unittest

from slab_defect_calib.camera_bias_debiaser import CameraBiasDebiaser, DebiaserError
from slab_defect_calib.caster_signal_ingest import CasterSignalIngestor


class TestCameraBiasDebiaser(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CasterSignalIngestor()
        self.debiaser = CameraBiasDebiaser(prior_strength=20.0)

    def _make_norm(
        self,
        slab_id: str,
        grade: str,
        camera: str,
        raw_logit: float,
        defect_class: str,
        idx: int = 0,
    ):
        return self.ingestor.ingest_record(
            {
                "slab_id": slab_id,
                "heat_id": f"H-{idx // 10}",
                "grade_code": grade,
                "camera_id": camera,
                "cast_ts": 1000.0 + idx,
                "raw_logit": raw_logit,
                "features": {"crack_depth_mm": 0.6},
                "defect_class": defect_class,
            }
        )

    def test_camera_propensity_debias_and_rare_grade_shrinkage(self) -> None:
        records = []
        # Major grade Q355B: many clean TOP_WIDE (high propensity), fewer defective CORNER_OBLIQUE (low propensity)
        for i in range(40):
            records.append(self._make_norm(f"Q-TOP-{i}", "Q355B", "TOP_WIDE", -2.0, "clean", i))
        for i in range(6):
            records.append(
                self._make_norm(f"Q-CORNER-{i}", "Q355B", "CORNER_OBLIQUE", 2.4, "longitudinal_crack", 50 + i)
            )
        # Rare grade SILICON_30W: only 2 slabs, both positive -> raw rate 1.0, must shrink toward global prior
        records.append(self._make_norm("SI-1", "SILICON_30W", "TOP_WIDE", 1.8, "longitudinal_crack", 80))
        records.append(self._make_norm("SI-2", "SILICON_30W", "TOP_WIDE", 1.6, "longitudinal_crack", 81))

        priors = self.debiaser.estimate_grade_priors(records)
        q_prior = priors["Q355B"]
        si_prior = priors["SILICON_30W"]

        # Debiased Q355B rate must be strictly higher than raw rate because low-propensity corner defects are up-weighted
        self.assertGreater(q_prior.debiased_defect_rate, q_prior.raw_defect_rate)
        # Rare SILICON_30W must shrink significantly below raw 1.0 toward global prior
        self.assertEqual(si_prior.raw_defect_rate, 1.0)
        self.assertLess(si_prior.shrunk_defect_rate, 0.50)
        self.assertGreater(si_prior.shrunk_defect_rate, si_prior.global_prior_rate)
        self.assertLess(si_prior.shrinkage_weight, q_prior.shrinkage_weight)

    def test_stabilized_weight_cap_prevents_variance_explosion(self) -> None:
        debiaser = CameraBiasDebiaser(
            camera_propensities={"CORNER_OBLIQUE": 0.005, "TOP_WIDE": 0.95},
            min_propensity=0.05,
            max_weight_cap=6.0,
        )
        recs = [
            self._make_norm("S1", "Q355B", "TOP_WIDE", -1.5, "clean", 1),
            self._make_norm("S2", "Q355B", "CORNER_OBLIQUE", 2.0, "longitudinal_crack", 2),
        ]
        debiased, _ = debiaser.debias_batch(recs)
        self.assertLessEqual(debiased["S2"].sample_weight, 6.0)
        self.assertGreaterEqual(debiased["S2"].propensity, 0.05)

    def test_camera_illumination_offset_attenuates_overexposed_camera(self) -> None:
        recs = []
        for i in range(15):
            recs.append(self._make_norm(f"T-{i}", "Q355B", "TOP_WIDE", -1.0, "clean", i))
            recs.append(self._make_norm(f"B-{i}", "Q355B", "BOTTOM_WIDE", 3.0, "longitudinal_crack", 20 + i))
        debiased, _ = self.debiaser.debias_batch(recs)
        self.assertLess(debiased["B-0"].camera_offset_correction, 0.0)
        self.assertGreater(debiased["T-0"].camera_offset_correction, 0.0)

    def test_debias_batch_order_invariant(self) -> None:
        recs = [
            self._make_norm(f"S-{i}", "Q355B" if i % 2 == 0 else "IF_AUTO", "TOP_WIDE" if i % 3 else "NARROW_LEFT", -1.2 + 0.3 * i, "clean" if i < 5 else "longitudinal_crack", i)
            for i in range(12)
        ]
        res_a, priors_a = self.debiaser.debias_batch(recs)
        res_b, priors_b = self.debiaser.debias_batch(list(reversed(recs)))
        for sid in res_a:
            self.assertAlmostEqual(res_a[sid].adjusted_logit, res_b[sid].adjusted_logit, places=11)
        for grade in priors_a:
            self.assertAlmostEqual(
                priors_a[grade].shrunk_defect_rate,
                priors_b[grade].shrunk_defect_rate,
                places=11,
            )

    def test_extreme_logits_do_not_corrupt_camera_offsets(self) -> None:
        recs = [
            self._make_norm("N1", "Q355B", "TOP_WIDE", -1.0, "clean", 1),
            self._make_norm("N2", "Q355B", "TOP_WIDE", 1e5, "longitudinal_crack", 2),
            self._make_norm("N3", "Q355B", "BOTTOM_WIDE", -1e5, "clean", 3),
        ]
        debiased, _ = self.debiaser.debias_batch(recs)
        for item in debiased.values():
            self.assertTrue(math.isfinite(item.camera_offset_correction))
            self.assertTrue(math.isfinite(item.adjusted_logit))
            self.assertLess(abs(item.camera_offset_correction), 20.0)

    def test_invalid_constructor_parameters_rejected(self) -> None:
        with self.assertRaises(DebiaserError):
            CameraBiasDebiaser(min_propensity=0.0)
        with self.assertRaises(DebiaserError):
            CameraBiasDebiaser(max_weight_cap=0.5)
        with self.assertRaises(DebiaserError):
            CameraBiasDebiaser(camera_propensities={"TOP_WIDE": 1.5})


if __name__ == "__main__":
    unittest.main()
