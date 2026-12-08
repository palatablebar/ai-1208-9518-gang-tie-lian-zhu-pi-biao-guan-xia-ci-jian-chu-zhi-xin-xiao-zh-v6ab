"""Selection-bias correction across line-scan camera positions and rare steel-grade shrinkage."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from slab_defect_calib.caster_signal_ingest.contracts import NormalizedSlabRecord
from slab_defect_calib.order_free_moments.service import OrderFreeMomentEngine
from slab_defect_calib.slab_policy_ledger.contracts import GradePolicyVersion

from .contracts import CameraStratumStats, DebiasedSlabScore, DebiaserError, GradePriorEstimate

DEFAULT_CAMERA_PROPENSITIES: dict[str, float] = {
    "TOP_WIDE": 0.92,
    "BOTTOM_WIDE": 0.64,
    "NARROW_LEFT": 0.35,
    "NARROW_RIGHT": 0.38,
    "CORNER_OBLIQUE": 0.22,
}


def _safe_logit(prob: float, eps: float = 1e-6) -> float:
    clamped = max(eps, min(1.0 - eps, float(prob)))
    return math.log(clamped / (1.0 - clamped))


def _record_is_positive(record: NormalizedSlabRecord) -> float:
    if record.defect_class not in ("clean", "none", "ok", ""):
        return 1.0
    return 1.0 if record.raw_logit > 0.0 else 0.0


class CameraBiasDebiaser:
    """Corrects camera illumination sampling imbalance and stabilizes sparse steel-grade estimates."""

    def __init__(
        self,
        camera_propensities: Mapping[str, float] | None = None,
        min_propensity: float = 0.08,
        max_weight_cap: float = 10.0,
        prior_strength: float = 18.0,
        camera_offset_strength: float = 10.0,
    ) -> None:
        if not (0.0 < min_propensity <= 1.0):
            raise DebiaserError("min_propensity must be in (0, 1]")
        if max_weight_cap < 1.0:
            raise DebiaserError("max_weight_cap must be >= 1.0")
        if prior_strength <= 0.0:
            raise DebiaserError("prior_strength must be positive")
        self._propensities = dict(DEFAULT_CAMERA_PROPENSITIES)
        if camera_propensities:
            for cam, prop in camera_propensities.items():
                val = float(prop)
                if not math.isfinite(val) or val <= 0.0 or val > 1.0:
                    raise DebiaserError(f"invalid propensity for {cam}: {prop!r}")
                self._propensities[str(cam).upper()] = val
        self._min_propensity = float(min_propensity)
        self._max_weight_cap = float(max_weight_cap)
        self._prior_strength = float(prior_strength)
        self._camera_offset_strength = float(camera_offset_strength)
        self._moment_engine = OrderFreeMomentEngine()

    def camera_propensity(self, camera_id: str) -> float:
        raw = self._propensities.get(camera_id.upper(), 0.5)
        return max(self._min_propensity, min(1.0, raw))

    def _stabilized_weight(self, camera_id: str, mean_propensity: float) -> float:
        prop = self.camera_propensity(camera_id)
        raw_weight = mean_propensity / prop
        return max(0.1, min(self._max_weight_cap, raw_weight))

    def _compute_camera_logit_offsets(
        self,
        records: list[NormalizedSlabRecord],
    ) -> dict[str, float]:
        if not records:
            return {}
        # Clamp extreme logits only while estimating illumination camera bias offsets
        clipped_all = [max(-20.0, min(20.0, r.raw_logit)) for r in records]
        global_moment = self._moment_engine.summarize_channel("raw_logit", clipped_all)
        global_mean = global_moment.mean

        by_cam: dict[str, list[float]] = {}
        for rec in records:
            by_cam.setdefault(rec.camera_id, []).append(max(-20.0, min(20.0, rec.raw_logit)))

        offsets: dict[str, float] = {}
        for cam, vals in sorted(by_cam.items()):
            cam_moment = self._moment_engine.summarize_channel("raw_logit", vals)
            shrink = cam_moment.count / (cam_moment.count + self._camera_offset_strength)
            # Illumination exposure difference: attenuate systematic camera bias smoothly
            offsets[cam] = -0.35 * shrink * (cam_moment.mean - global_mean)
        return offsets

    def estimate_grade_priors(
        self,
        records: Iterable[NormalizedSlabRecord],
        fallback_global_rate: float = 0.12,
    ) -> dict[str, GradePriorEstimate]:
        all_records = sorted(records, key=lambda r: (r.grade_code, r.camera_id, r.slab_id))
        if not all_records:
            return {}

        mean_prop = sum(self.camera_propensity(r.camera_id) for r in all_records) / len(all_records)
        global_w_sum = 0.0
        global_wy_sum = 0.0
        by_grade: dict[str, list[NormalizedSlabRecord]] = {}

        for rec in all_records:
            w = self._stabilized_weight(rec.camera_id, mean_prop)
            y = _record_is_positive(rec)
            global_w_sum += w
            global_wy_sum += w * y
            by_grade.setdefault(rec.grade_code, []).append(rec)

        global_rate = (
            global_wy_sum / global_w_sum
            if global_w_sum > 0.0
            else fallback_global_rate
        )
        global_rate = max(0.01, min(0.99, global_rate))

        estimates: dict[str, GradePriorEstimate] = {}
        for grade_code, grade_recs in sorted(by_grade.items()):
            w_sum = 0.0
            w_sq_sum = 0.0
            wy_sum = 0.0
            raw_pos = 0.0
            cam_groups: dict[str, list[NormalizedSlabRecord]] = {}

            for rec in grade_recs:
                w = self._stabilized_weight(rec.camera_id, mean_prop)
                y = _record_is_positive(rec)
                w_sum += w
                w_sq_sum += w * w
                wy_sum += w * y
                raw_pos += y
                cam_groups.setdefault(rec.camera_id, []).append(rec)

            n_total = len(grade_recs)
            raw_rate = raw_pos / n_total
            debiased_rate = wy_sum / w_sum if w_sum > 0.0 else raw_rate
            n_eff = (w_sum * w_sum) / w_sq_sum if w_sq_sum > 0.0 else 0.0

            shrinkage_w = n_eff / (n_eff + self._prior_strength)
            shrunk_rate = shrinkage_w * debiased_rate + (1.0 - shrinkage_w) * global_rate
            shrunk_rate = max(0.005, min(0.995, shrunk_rate))

            logit_shift = _safe_logit(shrunk_rate) - _safe_logit(global_rate)
            logit_shift = max(-2.5, min(2.5, 0.4 * logit_shift))

            breakdown: dict[str, CameraStratumStats] = {}
            for cam, cam_recs in sorted(cam_groups.items()):
                prop = self.camera_propensity(cam)
                cam_w = self._stabilized_weight(cam, mean_prop)
                cam_pos = sum(_record_is_positive(r) for r in cam_recs) / len(cam_recs)
                clipped = [max(-20.0, min(20.0, r.raw_logit)) for r in cam_recs]
                cam_m = self._moment_engine.summarize_channel("raw_logit", clipped)
                breakdown[cam] = CameraStratumStats(
                    camera_id=cam,
                    sample_count=len(cam_recs),
                    propensity=prop,
                    stabilized_weight=cam_w,
                    raw_positive_rate=cam_pos,
                    weighted_logit_mean=cam_m.mean,
                    effective_sample_size=float(len(cam_recs)),
                )

            estimates[grade_code] = GradePriorEstimate(
                grade_code=grade_code,
                sample_count=n_total,
                effective_sample_size=n_eff,
                raw_defect_rate=raw_rate,
                debiased_defect_rate=debiased_rate,
                global_prior_rate=global_rate,
                shrunk_defect_rate=shrunk_rate,
                shrinkage_weight=shrinkage_w,
                logit_prior_shift=logit_shift,
                camera_breakdown=breakdown,
            )
        return estimates

    def debias_batch(
        self,
        records: Iterable[NormalizedSlabRecord],
        policies: Mapping[str, GradePolicyVersion] | None = None,
    ) -> tuple[dict[str, DebiasedSlabScore], dict[str, GradePriorEstimate]]:
        rec_list = list(records)
        if not rec_list:
            return {}, {}

        priors = self.estimate_grade_priors(rec_list)
        camera_offsets = self._compute_camera_logit_offsets(rec_list)
        mean_prop = sum(self.camera_propensity(r.camera_id) for r in rec_list) / len(rec_list)

        results: dict[str, DebiasedSlabScore] = {}
        for rec in rec_list:
            prop = self.camera_propensity(rec.camera_id)
            weight = self._stabilized_weight(rec.camera_id, mean_prop)
            cam_corr = camera_offsets.get(rec.camera_id, 0.0)
            prior = priors.get(rec.grade_code)
            prior_shift = prior.logit_prior_shift if prior is not None else 0.0
            if policies and rec.grade_code in policies:
                temp_hint = max(0.5, min(3.0, policies[rec.grade_code].temperature))
                cam_corr = cam_corr / temp_hint
            adjusted = rec.raw_logit + cam_corr + prior_shift
            results[rec.slab_id] = DebiasedSlabScore(
                slab_id=rec.slab_id,
                grade_code=rec.grade_code,
                camera_id=rec.camera_id,
                raw_logit=rec.raw_logit,
                propensity=prop,
                sample_weight=weight,
                camera_offset_correction=cam_corr,
                grade_shrinkage_shift=prior_shift,
                adjusted_logit=adjusted,
            )
        return results, priors
