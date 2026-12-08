"""Unit tests for order_free_moments."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from slab_defect_calib.order_free_moments import (
    MomentError,
    OrderFreeMomentEngine,
    merge_channel_moments,
)


class TestOrderFreeMoments(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = OrderFreeMomentEngine()

    def test_large_offset_variance_precision(self) -> None:
        base = 1e9
        offsets = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
        shifted_values = [base + x for x in offsets]
        moments = self.engine.summarize_channel("slab_temp_c", shifted_values)

        expected_mean = base + statistics.fmean(offsets)
        expected_var = statistics.pvariance(offsets)
        self.assertAlmostEqual(moments.mean, expected_mean, places=6)
        self.assertAlmostEqual(moments.population_variance, expected_var, places=6)
        self.assertGreater(moments.population_variance, 0.0)
        self.assertAlmostEqual(moments.sample_variance, statistics.variance(offsets), places=6)

    def test_arbitrary_permutation_strict_equivalence(self) -> None:
        rng = random.Random(1234)
        rows = [
            {
                "crack_depth_mm": 1e7 + rng.uniform(-3.0, 3.0),
                "crack_length_mm": rng.gauss(80.0, 15.0),
                "slab_temp_c": 960.0 + rng.uniform(-25.0, 25.0),
            }
            for _ in range(48)
        ]
        ref = self.engine.summarize_records("Q355B", rows)

        for seed in (7, 19, 91, 204):
            perm = list(rows)
            random.Random(seed).shuffle(perm)
            cand = self.engine.summarize_records("Q355B", perm)
            self.assertEqual(ref.record_count, cand.record_count)
            for ch in ref.channels:
                self.assertAlmostEqual(ref.channels[ch].mean, cand.channels[ch].mean, places=10)
                self.assertAlmostEqual(
                    ref.channels[ch].population_variance,
                    cand.channels[ch].population_variance,
                    places=10,
                )
                self.assertAlmostEqual(ref.channels[ch].skewness, cand.channels[ch].skewness, places=9)
                self.assertAlmostEqual(
                    ref.channels[ch].excess_kurtosis,
                    cand.channels[ch].excess_kurtosis,
                    places=9,
                )
            for pair in ref.covariances:
                self.assertAlmostEqual(
                    ref.covariances[pair].population_covariance,
                    cand.covariances[pair].population_covariance,
                    places=10,
                )

    def test_chunk_split_equivalence_single_vs_random_vs_full(self) -> None:
        rng = random.Random(77)
        rows = [
            {
                "crack_depth_mm": 1e8 + rng.uniform(-2.0, 2.0),
                "crack_length_mm": rng.uniform(10.0, 180.0),
                "slab_temp_c": rng.uniform(900.0, 1020.0),
                "scale_thickness_um": rng.uniform(20.0, 90.0),
            }
            for _ in range(35)
        ]
        full_summary = self.engine.summarize_records("IF_AUTO", rows)

        single_chunks = [self.engine.summarize_records("IF_AUTO", [r]) for r in rows]
        merged_single = self.engine.merge_chunks(single_chunks)

        random_chunks = []
        idx = 0
        for sz in (2, 7, 1, 9, 4, 6, 3, 3):
            random_chunks.append(self.engine.summarize_records("IF_AUTO", rows[idx : idx + sz]))
            idx += sz
        merged_random = self.engine.merge_chunks(random_chunks)

        for candidate in (merged_single, merged_random):
            self.assertEqual(full_summary.record_count, candidate.record_count)
            for ch, m_full in full_summary.channels.items():
                m_cand = candidate.channels[ch]
                self.assertAlmostEqual(m_full.mean, m_cand.mean, places=8)
                self.assertAlmostEqual(m_full.population_variance, m_cand.population_variance, places=8)
                self.assertAlmostEqual(m_full.skewness, m_cand.skewness, places=7)
                self.assertAlmostEqual(m_full.excess_kurtosis, m_cand.excess_kurtosis, places=7)
            for pair, c_full in full_summary.covariances.items():
                self.assertAlmostEqual(
                    c_full.population_covariance,
                    candidate.covariances[pair].population_covariance,
                    places=8,
                )

    def test_constant_stream_reports_zero_variance_without_errors(self) -> None:
        vals = [955.5] * 25
        cm = self.engine.summarize_channel("slab_temp_c", vals)
        self.assertEqual(cm.count, 25)
        self.assertAlmostEqual(cm.mean, 955.5, places=12)
        self.assertEqual(cm.population_variance, 0.0)
        self.assertEqual(cm.population_std, 0.0)
        self.assertEqual(cm.skewness, 0.0)
        self.assertEqual(cm.excess_kurtosis, 0.0)
        self.assertTrue(cm.is_constant())

    def test_covariance_correlation_matches_linear_relationship(self) -> None:
        rows = [{"crack_depth_mm": float(i), "crack_length_mm": 10.0 + 3.5 * i} for i in range(1, 21)]
        summary = self.engine.summarize_records("Q355B", rows)
        cov = summary.covariances[("crack_depth_mm", "crack_length_mm")]
        std_a = summary.channels["crack_depth_mm"].population_std
        std_b = summary.channels["crack_length_mm"].population_std
        self.assertAlmostEqual(cov.correlation(std_a, std_b), 1.0, places=12)

    def test_mismatched_channel_or_empty_merge_raises(self) -> None:
        m1 = self.engine.summarize_channel("ch_a", [1.0, 2.0])
        m2 = self.engine.summarize_channel("ch_b", [3.0, 4.0])
        with self.assertRaises(MomentError):
            merge_channel_moments(m1, m2)
        with self.assertRaises(MomentError):
            self.engine.merge_chunks([])
        with self.assertRaises(MomentError):
            self.engine.summarize_channel("ch_a", [1.0, math.nan])


if __name__ == "__main__":
    unittest.main()
