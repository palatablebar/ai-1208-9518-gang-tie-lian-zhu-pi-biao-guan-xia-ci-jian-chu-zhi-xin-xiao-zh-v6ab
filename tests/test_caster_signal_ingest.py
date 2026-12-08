"""Unit tests for caster_signal_ingest."""

from __future__ import annotations

import math
import unittest

from slab_defect_calib.caster_signal_ingest import (
    CasterSignalIngestor,
    FeatureState,
    IngestValidationError,
    RawSlabObservation,
)


class TestCasterSignalIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CasterSignalIngestor(max_late_arrival_seconds=600.0)

    def test_three_state_missingness_and_unit_harmonization(self) -> None:
        raw = {
            "slab_id": "SLAB-1001",
            "heat_id": "HEAT-21",
            "grade_code": "q355b",
            "camera_id": "top_wide",
            "cast_ts": 1765000000.0,
            "ingest_ts": 1765000005.0,
            "raw_logit": 1.25,
            "features": {
                "crack_depth_mm": 2500.0,
                "crack_length_mm": None,
                "slab_temp_c": 1223.15,
                "scale_thickness_um": -999.0,
                "illumination_lux": 14.5,
            },
            "feature_units": {
                "crack_depth_mm": "um",
                "slab_temp_c": "K",
                "illumination_lux": "klux",
            },
            "defect_class": "longitudinal_crack",
        }
        rec = self.ingestor.ingest_record(raw)
        self.assertEqual(rec.grade_code, "Q355B")
        self.assertEqual(rec.camera_id, "TOP_WIDE")
        self.assertEqual(rec.features["crack_depth_mm"].state, FeatureState.OBSERVED)
        self.assertAlmostEqual(rec.observed_values["crack_depth_mm"], 2.5, places=6)
        self.assertAlmostEqual(rec.observed_values["slab_temp_c"], 950.0, places=6)
        self.assertAlmostEqual(rec.observed_values["illumination_lux"], 14500.0, places=6)
        self.assertEqual(rec.features["crack_length_mm"].state, FeatureState.MISSING_NOT_MEASURED)
        self.assertEqual(rec.features["scale_thickness_um"].state, FeatureState.SENSOR_STUCK_SENTINEL)
        self.assertIn("crack_length_mm", rec.missing_channels)
        self.assertIn("scale_thickness_um", rec.stuck_channels)
        self.assertNotIn("crack_length_mm", rec.observed_values)
        self.assertNotIn("scale_thickness_um", rec.observed_values)
        self.assertAlmostEqual(rec.stuck_ratio, 0.2, places=6)

    def test_string_tokens_and_nan_classified_as_missing_or_stuck(self) -> None:
        raw = RawSlabObservation(
            slab_id="SLAB-1002",
            heat_id="HEAT-21",
            grade_code="IF_AUTO",
            camera_id="NARROW_LEFT",
            cast_ts=1765000010.0,
            ingest_ts=1765000012.0,
            raw_logit=-0.4,
            features={
                "crack_depth_mm": "NA",
                "crack_length_mm": "STUCK",
                "slab_temp_c": float("nan"),
                "scale_thickness_um": 42.0,
                "illumination_lux": 12000.0,
            },
        )
        rec = self.ingestor.ingest_record(raw)
        self.assertEqual(rec.features["crack_depth_mm"].state, FeatureState.MISSING_NOT_MEASURED)
        self.assertEqual(rec.features["crack_length_mm"].state, FeatureState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(rec.features["slab_temp_c"].state, FeatureState.SENSOR_STUCK_SENTINEL)
        self.assertAlmostEqual(rec.stuck_ratio, 0.4, places=6)

    def test_out_of_order_batch_sorted_canonically_by_event_time(self) -> None:
        records = [
            {
                "slab_id": "SLAB-C",
                "heat_id": "HEAT-2",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 300.0,
                "ingest_ts": 305.0,
                "raw_logit": -1.0,
                "features": {"crack_depth_mm": 0.4},
            },
            {
                "slab_id": "SLAB-A",
                "heat_id": "HEAT-1",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 100.0,
                "ingest_ts": 900.0,
                "raw_logit": 0.5,
                "features": {"crack_depth_mm": 1.2},
            },
            {
                "slab_id": "SLAB-B",
                "heat_id": "HEAT-1",
                "grade_code": "IF_AUTO",
                "camera_id": "BOTTOM_WIDE",
                "cast_ts": 200.0,
                "ingest_ts": 201.0,
                "raw_logit": 0.1,
                "features": {"crack_depth_mm": 0.8},
            },
        ]
        summary = self.ingestor.ingest_batch(records, watermark_ts=150.0)
        self.assertEqual([r.slab_id for r in summary.accepted], ["SLAB-A", "SLAB-B", "SLAB-C"])
        self.assertEqual(summary.late_arrivals, 1)
        self.assertTrue(summary.accepted[0].is_late_arrival)
        self.assertEqual(len(summary.by_grade["Q355B"]), 2)
        self.assertEqual(len(summary.by_heat["HEAT-1"]), 2)

    def test_malformed_records_quarantined_without_breaking_batch(self) -> None:
        batch = [
            {
                "slab_id": "SLAB-OK",
                "heat_id": "HEAT-9",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 100.0,
                "raw_logit": 0.3,
                "features": {"crack_depth_mm": 0.5},
            },
            {
                "slab_id": "SLAB-BAD-CAM",
                "heat_id": "HEAT-9",
                "grade_code": "Q355B",
                "camera_id": "SIDE_LASER",
                "cast_ts": 101.0,
                "raw_logit": 0.3,
            },
            {
                "slab_id": "SLAB-INF",
                "heat_id": "HEAT-9",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 102.0,
                "raw_logit": math.inf,
            },
        ]
        summary = self.ingestor.ingest_batch(batch)
        self.assertEqual(len(summary.accepted), 1)
        self.assertEqual(len(summary.quarantined), 2)
        self.assertIn("IngestValidationError", summary.quarantine_reasons)

    def test_unsupported_unit_raises_validation_error(self) -> None:
        with self.assertRaises(IngestValidationError):
            self.ingestor.ingest_record(
                {
                    "slab_id": "SLAB-U",
                    "heat_id": "HEAT-1",
                    "grade_code": "Q355B",
                    "camera_id": "TOP_WIDE",
                    "cast_ts": 100.0,
                    "raw_logit": 0.0,
                    "features": {"crack_depth_mm": 1.0},
                    "feature_units": {"crack_depth_mm": "furlong"},
                }
            )

    def test_digest_is_order_independent_for_feature_dict_keys(self) -> None:
        r1 = self.ingestor.ingest_record(
            {
                "slab_id": "SLAB-D",
                "heat_id": "HEAT-3",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 500.0,
                "raw_logit": -0.7,
                "features": {"crack_depth_mm": 1.0, "slab_temp_c": 950.0},
            }
        )
        r2 = self.ingestor.ingest_record(
            {
                "slab_id": "SLAB-D",
                "heat_id": "HEAT-3",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 500.0,
                "raw_logit": -0.7,
                "features": {"slab_temp_c": 1223.15, "crack_depth_mm": 1000.0},
                "feature_units": {"slab_temp_c": "K", "crack_depth_mm": "um"},
            }
        )
        self.assertEqual(r1.payload_digest, r2.payload_digest)


if __name__ == "__main__":
    unittest.main()
