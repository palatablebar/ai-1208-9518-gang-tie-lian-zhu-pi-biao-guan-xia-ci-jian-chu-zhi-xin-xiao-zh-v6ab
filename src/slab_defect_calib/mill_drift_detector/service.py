"""Causal event-time sliding-window drift monitor with degenerate-bucket and rollback safety."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from slab_defect_calib.caster_signal_ingest.contracts import NormalizedSlabRecord
from slab_defect_calib.order_free_moments.service import OrderFreeMomentEngine
from slab_defect_calib.score_logit_calibrator.contracts import CalibratedSlabScore
from slab_defect_calib.slab_policy_ledger.contracts import GradePolicyVersion, LabFeedbackRecord

from .contracts import (
    DriftBaselineSnapshot,
    DriftError,
    DriftObservationEntry,
    DriftSeverity,
    HeatDriftReport,
    WindowHealth,
)

PROB_BIN_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.000001)
SMOOTHING_EPS = 1e-4


def _histogram_proportions(probs: Sequence[float]) -> tuple[float, ...]:
    num_bins = len(PROB_BIN_EDGES) - 1
    if not probs:
        uniform = 1.0 / num_bins
        return tuple(uniform for _ in range(num_bins))
    counts = [0.0] * num_bins
    for p in probs:
        clamped = max(0.0, min(1.0, float(p)))
        idx = min(num_bins - 1, int(clamped * num_bins))
        counts[idx] += 1.0
    total = float(len(probs))
    smoothed = [(c / total) + SMOOTHING_EPS for c in counts]
    norm = sum(smoothed)
    return tuple(v / norm for v in smoothed)


def _compute_psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual):
        pe = max(SMOOTHING_EPS, float(e))
        pa = max(SMOOTHING_EPS, float(a))
        total += (pa - pe) * math.log(pa / pe)
    return max(0.0, total)


def _compute_binned_w1(expected: Sequence[float], actual: Sequence[float]) -> float:
    bin_width = 1.0 / max(1, len(expected))
    cdf_e = 0.0
    cdf_a = 0.0
    dist = 0.0
    for e, a in zip(expected, actual):
        cdf_e += float(e)
        cdf_a += float(a)
        dist += abs(cdf_e - cdf_a) * bin_width
    return max(0.0, dist)


class MillDriftDetector:
    """Monitors heat-window defect distribution drift with strict causal time isolation."""

    def __init__(
        self,
        window_seconds: float = 7200.0,
        warning_psi: float = 0.12,
        critical_psi: float = 0.25,
        warning_rate_delta: float = 0.06,
        critical_rate_delta: float = 0.14,
        min_effective_samples: int = 6,
    ) -> None:
        if window_seconds <= 0.0:
            raise DriftError("window_seconds must be positive")
        if not (0.0 < warning_psi < critical_psi):
            raise DriftError("warning_psi must be strictly positive and < critical_psi")
        self._window_seconds = float(window_seconds)
        self._warning_psi = float(warning_psi)
        self._critical_psi = float(critical_psi)
        self._warning_rate_delta = float(warning_rate_delta)
        self._critical_rate_delta = float(critical_rate_delta)
        self._min_effective_samples = max(1, int(min_effective_samples))
        self._moment_engine = OrderFreeMomentEngine()
        self._baselines: dict[str, DriftBaselineSnapshot] = {}
        self._entries_by_grade: dict[str, dict[str, DriftObservationEntry]] = {}
        self._invalidation_count = 0

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_grade(self, grade_code: str) -> bool:
        existed = grade_code in self._baselines or grade_code in self._entries_by_grade
        self._baselines.pop(grade_code, None)
        self._entries_by_grade.pop(grade_code, None)
        if existed:
            self._invalidation_count += 1
        return existed

    def purge_stale(self, active_tokens: Mapping[str, tuple[str, int, int]]) -> list[str]:
        purged: list[str] = []
        grades = set(self._baselines.keys()) | set(self._entries_by_grade.keys())
        for grade_code in sorted(grades):
            expected = active_tokens.get(grade_code)
            baseline = self._baselines.get(grade_code)
            if expected is None or (baseline is not None and baseline.cache_token() != expected):
                self.invalidate_grade(grade_code)
                purged.append(grade_code)
        return purged

    def get_baseline(self, grade_code: str, policy: GradePolicyVersion) -> DriftBaselineSnapshot | None:
        snap = self._baselines.get(grade_code)
        if snap is None:
            return None
        if snap.cache_token() != policy.cache_token():
            self.invalidate_grade(grade_code)
            return None
        return snap

    def set_baseline(
        self,
        policy: GradePolicyVersion,
        probabilities: Sequence[float],
    ) -> DriftBaselineSnapshot:
        probs = [max(0.0, min(1.0, float(p))) for p in probabilities]
        props = _histogram_proportions(probs)
        if probs:
            cm = self._moment_engine.summarize_channel("calibrated_prob", probs)
            mean_p = cm.mean
            std_p = cm.population_std
        else:
            mean_p = 0.15
            std_p = 0.0
        snap = DriftBaselineSnapshot(
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            bin_proportions=props,
            mean_prob=mean_p,
            std_prob=std_p,
            sample_count=len(probs),
        )
        self._baselines[policy.grade_code] = snap
        return snap

    def record_observations(
        self,
        records: Iterable[NormalizedSlabRecord],
        calibrated_by_slab: Mapping[str, CalibratedSlabScore],
        policy: GradePolicyVersion,
    ) -> int:
        existing_base = self._baselines.get(policy.grade_code)
        if existing_base is not None and existing_base.cache_token() != policy.cache_token():
            self.invalidate_grade(policy.grade_code)

        bucket = self._entries_by_grade.setdefault(policy.grade_code, {})
        # Remove any stale-epoch entries if present
        for slab_id, entry in list(bucket.items()):
            if (entry.grade_code, entry.policy_version, entry.policy_epoch) != policy.cache_token():
                bucket.pop(slab_id, None)

        added = 0
        for rec in records:
            if rec.grade_code != policy.grade_code:
                continue
            cal = calibrated_by_slab.get(rec.slab_id)
            if cal is None:
                continue
            if (cal.grade_code, cal.policy_version, cal.policy_epoch) != policy.cache_token():
                continue
            bucket[rec.slab_id] = DriftObservationEntry(
                slab_id=rec.slab_id,
                heat_id=rec.heat_id,
                grade_code=rec.grade_code,
                cast_ts=rec.cast_ts,
                ingest_ts=rec.ingest_ts,
                calibrated_prob=cal.calibrated_prob,
                is_ood=cal.ood.is_ood,
                policy_version=policy.version,
                policy_epoch=policy.policy_epoch,
            )
            added += 1

        if policy.grade_code not in self._baselines and bucket:
            ordered_probs = [e.calibrated_prob for e in sorted(bucket.values(), key=lambda x: (x.cast_ts, x.slab_id))]
            self.set_baseline(policy, ordered_probs)
        return added

    def evaluate_causal_window(
        self,
        policy: GradePolicyVersion,
        window_end_ts: float,
        knowledge_ts: float | None = None,
        lab_feedbacks: Sequence[LabFeedbackRecord] = (),
        window_seconds: float | None = None,
    ) -> HeatDriftReport:
        win_s = float(window_seconds) if window_seconds is not None else self._window_seconds
        if win_s <= 0.0:
            raise DriftError("window_seconds must be positive")
        win_end = float(window_end_ts)
        win_start = win_end - win_s
        know_ts = float(knowledge_ts) if knowledge_ts is not None else win_end

        baseline = self.get_baseline(policy.grade_code, policy)
        entries = list(self._entries_by_grade.get(policy.grade_code, {}).values())
        visible = [
            e
            for e in entries
            if (e.grade_code, e.policy_version, e.policy_epoch) == policy.cache_token()
            and e.is_visible_in_window(win_start, win_end, know_ts)
        ]
        visible.sort(key=lambda e: (e.cast_ts, e.slab_id))

        visible_fb = [
            fb
            for fb in lab_feedbacks
            if fb.grade_code == policy.grade_code
            and fb.event_ts >= win_start
            and fb.is_visible_at(event_cutoff_ts=win_end, knowledge_ts=know_ts)
        ]
        lab_rate = (
            sum(1.0 for fb in visible_fb if fb.confirmed_defect) / len(visible_fb)
            if visible_fb
            else None
        )

        n_samples = len(visible)
        if n_samples == 0:
            return HeatDriftReport(
                grade_code=policy.grade_code,
                policy_version=policy.version,
                policy_epoch=policy.policy_epoch,
                window_start_ts=win_start,
                window_end_ts=win_end,
                knowledge_ts=know_ts,
                sample_count=0,
                positive_count=0,
                negative_count=0,
                ood_count=0,
                lab_feedback_count=len(visible_fb),
                lab_confirmed_rate=lab_rate,
                predicted_mean_prob=0.0,
                psi_score=0.0,
                wasserstein_1d=0.0,
                rate_delta=0.0,
                severity=DriftSeverity.DEGENERATE_SAFE,
                window_health=WindowHealth.EMPTY,
                degenerate_note="empty_causal_window",
            )

        probs = [e.calibrated_prob for e in visible]
        pos_count = sum(1 for p in probs if p >= policy.spot_threshold)
        neg_count = n_samples - pos_count
        ood_count = sum(1 for e in visible if e.is_ood)

        prob_moments = self._moment_engine.summarize_channel("calibrated_prob", probs)
        pred_mean = prob_moments.mean
        actual_hist = _histogram_proportions(probs)

        if baseline is None:
            baseline = self.set_baseline(policy, probs)

        psi = _compute_psi(baseline.bin_proportions, actual_hist)
        w1 = _compute_binned_w1(baseline.bin_proportions, actual_hist)
        if lab_rate is not None:
            rate_delta = abs(lab_rate - pred_mean)
        else:
            rate_delta = abs(pred_mean - baseline.mean_prob)

        if n_samples < self._min_effective_samples:
            return HeatDriftReport(
                grade_code=policy.grade_code,
                policy_version=policy.version,
                policy_epoch=policy.policy_epoch,
                window_start_ts=win_start,
                window_end_ts=win_end,
                knowledge_ts=know_ts,
                sample_count=n_samples,
                positive_count=pos_count,
                negative_count=neg_count,
                ood_count=ood_count,
                lab_feedback_count=len(visible_fb),
                lab_confirmed_rate=lab_rate,
                predicted_mean_prob=pred_mean,
                psi_score=psi,
                wasserstein_1d=w1,
                rate_delta=rate_delta,
                severity=DriftSeverity.DEGENERATE_SAFE,
                window_health=WindowHealth.INSUFFICIENT_SAMPLES,
                degenerate_note=f"sample_count_{n_samples}_below_{self._min_effective_samples}",
            )

        note = ""
        if pos_count == 0:
            health = WindowHealth.ALL_QUALIFIED
            note = "all_qualified_zero_defect_window"
        elif neg_count == 0:
            health = WindowHealth.ALL_DEFECTIVE
            note = "all_defective_window"
        else:
            health = WindowHealth.HEALTHY

        if (
            psi >= self._critical_psi
            or rate_delta >= self._critical_rate_delta
            or (health is WindowHealth.ALL_DEFECTIVE and baseline.mean_prob < 0.5)
        ):
            severity = DriftSeverity.CRITICAL
        elif psi >= self._warning_psi or rate_delta >= self._warning_rate_delta:
            severity = DriftSeverity.WARNING
        else:
            severity = DriftSeverity.NORMAL

        return HeatDriftReport(
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            window_start_ts=win_start,
            window_end_ts=win_end,
            knowledge_ts=know_ts,
            sample_count=n_samples,
            positive_count=pos_count,
            negative_count=neg_count,
            ood_count=ood_count,
            lab_feedback_count=len(visible_fb),
            lab_confirmed_rate=lab_rate,
            predicted_mean_prob=pred_mean,
            psi_score=psi,
            wasserstein_1d=w1,
            rate_delta=rate_delta,
            severity=severity,
            window_health=health,
            degenerate_note=note,
        )
