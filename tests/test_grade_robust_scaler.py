"""Unit tests for grade_robust_scaler."""

from __future__ import annotations

import math
import unittest

from slab_defect_calib.caster_signal_ingest import CasterSignalIngestor
from slab_defect_calib.grade_robust_scaler import GradeRobustScaler, ScalerError
from slab_defect_calib.slab_policy_ledger import GradePolicyVersion, PolicyStatus


def _make_policy(
    grade: str = "Q355B",
    version: int = 1,
    epoch: int = 1,
    scales: dict[str, float] | None = None,
    offsets: dict[str, float] | None = None,
) -> GradePolicyVersion:
    return GradePolicyVersion(
        grade_code=grade,
        version=version,
        policy_epoch=epoch,
        status=PolicyStatus.ACTIVE,
        temperature=1.2,
        slope=1.05,
        intercept=-0.3,
        spot_threshold=0.28,
        full_threshold=0.62,
        scrap_threshold=0.88,
        feature_scales=scales or {},
        feature_offsets=offsets or {},
    )


class TestGradeRobustScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CasterSignalIngestor()
        self.scaler = GradeRobustScaler()

    def _build_records(self, values: list[tuple[float, float, float]], grade: str = "Q355B"):
        raw = []
        for idx, (depth, temp, illum) in enumerate(values):
            raw.append(
                {
                    "slab_id": f"S-{idx}",
                    "heat_id": "H-1",
                    "grade_code": grade,
                    "camera_id": "TOP_WIDE",
                    "cast_ts": 1000.0 + idx * 10.0,
                    "raw_logit": -0.5 + 0.1 * idx,
                    "features": {
                        "crack_depth_mm": depth,
                        "crack_length_mm": 50.0 + depth * 10.0,
                        "slab_temp_c": temp,
                        "scale_thickness_um": 40.0 + idx * 0.5,
                        "illumination_lux": illum,
                    },
                }
            )
        return list(self.ingestor.ingest_batch(raw).accepted)

    def test_affine_scale_and_shift_invariance(self) -> None:
        base_vals = [(0.2 + 0.15 * i, 930.0 + 4.0 * i, 12000.0 + 300.0 * i) for i in range(12)]
        transformed_vals = [(d * 100.0 + 5000.0, t * 1.8 + 32.0, l * 0.001 + 25.0) for d, t, l in base_vals]

        recs_a = self._build_records(base_vals)
        recs_b = self._build_records(transformed_vals)
        policy = _make_policy()

        scaler_a = GradeRobustScaler()
        scaler_b = GradeRobustScaler()
        state_a = scaler_a.fit_or_update(recs_a, policy)
        state_b = scaler_b.fit_or_update(recs_b, policy)

        for ra, rb in zip(recs_a, recs_b):
            sa = scaler_a.transform_record(ra, policy, state=state_a)
            sb = scaler_b.transform_record(rb, policy, state=state_b)
            for ch in ("crack_depth_mm", "slab_temp_c", "illumination_lux"):
                self.assertAlmostEqual(sa.z_scores[ch], sb.z_scores[ch], places=9)
                self.assertAlmostEqual(sa.robust_scores[ch], sb.robust_scores[ch], places=9)

    def test_zero_variance_constant_channel_guard(self) -> None:
        vals = [(0.5, 960.0, 15000.0) for _ in range(10)]
        recs = self._build_records(vals)
        policy = _make_policy()
        state = self.scaler.fit_or_update(recs, policy)

        self.assertIn("crack_depth_mm", state.constant_channels)
        self.assertIn("slab_temp_c", state.constant_channels)
        scaled = self.scaler.transform_record(recs[0], policy, state=state)
        self.assertEqual(scaled.z_scores["crack_depth_mm"], 0.0)
        self.assertEqual(scaled.z_scores["slab_temp_c"], 0.0)
        self.assertTrue(math.isfinite(scaled.feature_norm_l2))

    def test_incremental_updates_match_single_batch_fit(self) -> None:
        vals = [(0.1 * i, 920.0 + 3.0 * i, 11000.0 + 250.0 * i) for i in range(1, 17)]
        recs = self._build_records(vals)
        policy = _make_policy()

        full_scaler = GradeRobustScaler()
        full_state = full_scaler.fit_or_update(recs, policy)

        inc_scaler = GradeRobustScaler()
        inc_scaler.fit_or_update(recs[:5], policy)
        inc_scaler.fit_or_update(recs[5:11], policy)
        inc_state = inc_scaler.fit_or_update(recs[11:], policy)

        self.assertEqual(full_state.record_count, inc_state.record_count)
        for ch in full_state.channels:
            self.assertAlmostEqual(full_state.channels[ch].center, inc_state.channels[ch].center, places=10)
            self.assertAlmostEqual(full_state.channels[ch].spread, inc_state.channels[ch].spread, places=10)

    def test_policy_epoch_change_invalidates_stale_cache(self) -> None:
        vals = [(0.2 + 0.1 * i, 940.0 + 2.0 * i, 13000.0 + 100.0 * i) for i in range(8)]
        recs = self._build_records(vals)
        pol_e1 = _make_policy(version=1, epoch=1, scales={"crack_depth_mm": 1.0})
        pol_e2 = _make_policy(version=1, epoch=2, scales={"crack_depth_mm": 10.0})

        self.scaler.fit_or_update(recs, pol_e1)
        self.assertIsNotNone(self.scaler.get_cached_state("Q355B", pol_e1))
        self.assertIsNone(self.scaler.get_cached_state("Q355B", pol_e2))
        self.assertGreaterEqual(self.scaler.invalidation_count, 1)

        rebuilt = self.scaler.fit_or_update(recs, pol_e2)
        self.assertEqual(rebuilt.policy_epoch, 2)
        self.assertAlmostEqual(rebuilt.channels["crack_depth_mm"].policy_scale, 10.0, places=6)

    def test_purge_stale_clears_outdated_grades(self) -> None:
        recs_a = self._build_records([(0.5, 950.0, 12000.0), (1.0, 960.0, 12500.0)], grade="Q355B")
        recs_b = self._build_records([(0.3, 940.0, 12100.0), (0.8, 955.0, 12800.0)], grade="IF_AUTO")
        pol_a = _make_policy(grade="Q355B", version=1, epoch=1)
        pol_b = _make_policy(grade="IF_AUTO", version=1, epoch=2)
        self.scaler.fit_or_update(recs_a, pol_a)
        self.scaler.fit_or_update(recs_b, pol_b)

        purged = self.scaler.purge_stale({"Q355B": ("Q355B", 1, 1), "IF_AUTO": ("IF_AUTO", 1, 5)})
        self.assertEqual(purged, ["IF_AUTO"])
        self.assertIsNotNone(self.scaler.get_cached_state("Q355B", pol_a))
        self.assertIsNone(self.scaler.get_cached_state("IF_AUTO", pol_b))

    def test_mismatched_grade_policy_raises_scaler_error(self) -> None:
        recs = self._build_records([(0.5, 950.0, 12000.0)], grade="Q355B")
        other_pol = _make_policy(grade="IF_AUTO")
        with self.assertRaises(ScalerError):
            self.scaler.transform_record(recs[0], other_pol)


if __name__ == "__main__":
    unittest.main()
