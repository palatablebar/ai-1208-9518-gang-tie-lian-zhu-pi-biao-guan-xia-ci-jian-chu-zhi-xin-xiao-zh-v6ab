"""End-to-end pipeline coordinator with synchronized cross-module policy version propagation."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

from slab_defect_calib.camera_bias_debiaser.service import CameraBiasDebiaser
from slab_defect_calib.caster_signal_ingest.contracts import NormalizedSlabRecord, RawSlabObservation
from slab_defect_calib.caster_signal_ingest.service import CasterSignalIngestor
from slab_defect_calib.grade_robust_scaler.service import GradeRobustScaler
from slab_defect_calib.mill_drift_detector.contracts import HeatDriftReport
from slab_defect_calib.mill_drift_detector.service import MillDriftDetector
from slab_defect_calib.order_free_moments.service import OrderFreeMomentEngine
from slab_defect_calib.scarfing_grade_arbiter.contracts import ArbiterCostProfile, ScarfingDecision
from slab_defect_calib.scarfing_grade_arbiter.service import ScarfingGradeArbiter
from slab_defect_calib.score_logit_calibrator.service import ScoreLogitCalibrator
from slab_defect_calib.slab_policy_ledger.contracts import (
    GradePolicyVersion,
    LabFeedbackRecord,
    PolicyNotFoundError,
    PolicyPublishRequest,
)
from slab_defect_calib.slab_policy_ledger.service import SlabPolicyLedger

FALLBACK_CONFIG: dict[str, Any] = {
    "service": {"wal_busy_timeout_ms": 5000},
    "ingest": {"sentinel_values": [-999.0, -9999.0, 99999.0, -1.0], "max_late_arrival_seconds": 3600.0},
    "debiaser": {"min_propensity": 0.08, "max_weight_cap": 10.0, "prior_strength": 18.0},
    "calibrator": {"ood_z_threshold": 5.5, "ood_stuck_ratio_threshold": 0.4, "ood_logit_support_gap": 18.0},
    "drift": {"window_seconds": 7200.0, "warning_psi": 0.12, "critical_psi": 0.25, "warning_rate_delta": 0.06, "critical_rate_delta": 0.14, "min_effective_samples": 6},
    "arbiter": {"missed_crack_cost": 9500.0, "spot_scarf_cost": 420.0, "full_scarf_cost": 1450.0, "scrap_downgrade_cost": 6200.0, "review_hold_cost": 780.0, "drift_margin_tighten_warn": 0.04, "drift_margin_tighten_crit": 0.10},
    "default_grades": {
        "Q355B": {"temperature": 1.20, "slope": 1.05, "intercept": -0.30, "spot_threshold": 0.28, "full_threshold": 0.62, "scrap_threshold": 0.88},
        "IF_AUTO": {"temperature": 1.15, "slope": 1.12, "intercept": -0.15, "spot_threshold": 0.20, "full_threshold": 0.50, "scrap_threshold": 0.82},
        "SILICON_30W": {"temperature": 1.30, "slope": 1.18, "intercept": -0.10, "spot_threshold": 0.18, "full_threshold": 0.46, "scrap_threshold": 0.78},
    },
}


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    project_root = Path(__file__).resolve().parents[2]
    candidates.append(project_root / "config" / "defaults.json")
    for path in candidates:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                break
    return json.loads(json.dumps(FALLBACK_CONFIG))


class SlabCalibrationPipeline:
    """Orchestrates all 8 domain modules with synchronized policy epochs and cache invalidation."""

    def __init__(self, data_dir: str | Path, config_path: str | Path | None = None) -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._config = load_default_config(config_path)

        svc_cfg = self._config.get("service", {})
        ing_cfg = self._config.get("ingest", {})
        deb_cfg = self._config.get("debiaser", {})
        cal_cfg = self._config.get("calibrator", {})
        drf_cfg = self._config.get("drift", {})
        arb_cfg = self._config.get("arbiter", {})

        self.ledger = SlabPolicyLedger(
            db_path=self._data_dir / "slab_policy_ledger.db",
            busy_timeout_ms=int(svc_cfg.get("wal_busy_timeout_ms", 5000)),
        )
        self.ledger.bootstrap_defaults(self._config.get("default_grades", {}))

        self.ingestor = CasterSignalIngestor(
            sentinel_values=ing_cfg.get("sentinel_values", (-999.0, -9999.0, 99999.0, -1.0)),
            max_late_arrival_seconds=float(ing_cfg.get("max_late_arrival_seconds", 3600.0)),
        )
        self.moment_engine = OrderFreeMomentEngine()
        self.scaler = GradeRobustScaler()
        self.debiaser = CameraBiasDebiaser(
            camera_propensities=deb_cfg.get("camera_propensities"),
            min_propensity=float(deb_cfg.get("min_propensity", 0.08)),
            max_weight_cap=float(deb_cfg.get("max_weight_cap", 10.0)),
            prior_strength=float(deb_cfg.get("prior_strength", 18.0)),
        )
        self.calibrator = ScoreLogitCalibrator(
            ood_z_threshold=float(cal_cfg.get("ood_z_threshold", 5.5)),
            ood_stuck_ratio_threshold=float(cal_cfg.get("ood_stuck_ratio_threshold", 0.4)),
            ood_logit_support_gap=float(cal_cfg.get("ood_logit_support_gap", 18.0)),
        )
        self.drift_detector = MillDriftDetector(
            window_seconds=float(drf_cfg.get("window_seconds", 7200.0)),
            warning_psi=float(drf_cfg.get("warning_psi", 0.12)),
            critical_psi=float(drf_cfg.get("critical_psi", 0.25)),
            warning_rate_delta=float(drf_cfg.get("warning_rate_delta", 0.06)),
            critical_rate_delta=float(drf_cfg.get("critical_rate_delta", 0.14)),
            min_effective_samples=int(drf_cfg.get("min_effective_samples", 6)),
        )
        self.arbiter = ScarfingGradeArbiter(
            ledger=self.ledger,
            cost_profile=ArbiterCostProfile(
                missed_crack_cost=float(arb_cfg.get("missed_crack_cost", 9500.0)),
                spot_scarf_cost=float(arb_cfg.get("spot_scarf_cost", 420.0)),
                full_scarf_cost=float(arb_cfg.get("full_scarf_cost", 1450.0)),
                scrap_downgrade_cost=float(arb_cfg.get("scrap_downgrade_cost", 6200.0)),
                review_hold_cost=float(arb_cfg.get("review_hold_cost", 780.0)),
                drift_margin_tighten_warn=float(arb_cfg.get("drift_margin_tighten_warn", 0.04)),
                drift_margin_tighten_crit=float(arb_cfg.get("drift_margin_tighten_crit", 0.10)),
            ),
        )

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def _ensure_grade_policy(self, grade_code: str) -> GradePolicyVersion:
        code = grade_code.strip().upper()
        try:
            return self.ledger.get_active_policy(code)
        except PolicyNotFoundError:
            req = PolicyPublishRequest(
                grade_code=code,
                expected_version=0,
                temperature=1.25,
                slope=1.08,
                intercept=-0.35,
                spot_threshold=0.25,
                full_threshold=0.58,
                scrap_threshold=0.85,
                note="auto-provisioned specialty grade baseline",
            )
            return self.ledger.publish_policy(req)

    def _invalidate_grade_caches(self, grade_code: str) -> dict[str, bool]:
        return {
            "scaler_invalidated": self.scaler.invalidate_grade(grade_code),
            "calibrator_invalidated": self.calibrator.invalidate_grade(grade_code),
            "drift_invalidated": self.drift_detector.invalidate_grade(grade_code),
        }

    def publish_policy(self, req: PolicyPublishRequest) -> dict[str, Any]:
        policy = self.ledger.publish_policy(req)
        invalidated = self._invalidate_grade_caches(policy.grade_code)
        return {
            "policy": policy.to_dict(),
            "cache_invalidation": invalidated,
        }

    def rollback_policy(
        self,
        grade_code: str,
        target_version: int | None = None,
        reason: str = "operator rollback",
    ) -> dict[str, Any]:
        restored = self.ledger.rollback_policy(
            grade_code=grade_code.strip().upper(),
            target_version=target_version,
            reason=reason,
        )
        invalidated = self._invalidate_grade_caches(restored.grade_code)
        return {
            "policy": restored.to_dict(),
            "cache_invalidation": invalidated,
        }

    def evaluate_normalized(
        self,
        records: Sequence[NormalizedSlabRecord],
        knowledge_ts: float | None = None,
    ) -> dict[str, Any]:
        ordered = sorted(records, key=lambda r: (r.cast_ts, r.slab_id, r.camera_id))
        if not ordered:
            return {
                "decisions": [],
                "drift_reports": {},
                "priors": {},
                "policy_tokens": {},
            }

        by_grade: dict[str, list[NormalizedSlabRecord]] = {}
        for rec in ordered:
            by_grade.setdefault(rec.grade_code, []).append(rec)

        active_policies: dict[str, GradePolicyVersion] = {}
        active_tokens: dict[str, tuple[str, int, int]] = {}
        for grade in sorted(by_grade):
            pol = self._ensure_grade_policy(grade)
            active_policies[grade] = pol
            active_tokens[grade] = pol.cache_token()

        self.scaler.purge_stale(active_tokens)
        self.calibrator.purge_stale(active_tokens)
        self.drift_detector.purge_stale(active_tokens)

        scaler_states = {
            grade: self.scaler.fit_or_update(recs, active_policies[grade])
            for grade, recs in by_grade.items()
        }
        debiased_map, priors = self.debiaser.debias_batch(ordered, active_policies)

        scaled_map = {}
        calibrated_map = {}
        for rec in ordered:
            pol = active_policies[rec.grade_code]
            scaled = self.scaler.transform_record(rec, pol, state=scaler_states[rec.grade_code])
            scaled_map[rec.slab_id] = scaled
            calibrated_map[rec.slab_id] = self.calibrator.calibrate_slab(
                scaled=scaled,
                debiased=debiased_map[rec.slab_id],
                policy=pol,
                prior=priors.get(rec.grade_code),
            )

        drift_reports: dict[str, HeatDriftReport] = {}
        for grade, recs in sorted(by_grade.items()):
            pol = active_policies[grade]
            self.drift_detector.record_observations(recs, calibrated_map, pol)
            max_cast = max(r.cast_ts for r in recs)
            max_ingest = max(r.ingest_ts for r in recs)
            know = float(knowledge_ts) if knowledge_ts is not None else max(max_cast, max_ingest)
            feedbacks = self.ledger.list_lab_feedback(grade, include_retracted=True)
            drift_reports[grade] = self.drift_detector.evaluate_causal_window(
                policy=pol,
                window_end_ts=max_cast,
                knowledge_ts=know,
                lab_feedbacks=feedbacks,
            )

        decisions: list[ScarfingDecision] = []
        for rec in ordered:
            pol = active_policies[rec.grade_code]
            decision = self.arbiter.arbitrate(
                slab_id=rec.slab_id,
                heat_id=rec.heat_id,
                defect_class=rec.defect_class,
                payload_digest=rec.payload_digest,
                scaled=scaled_map[rec.slab_id],
                calibrated=calibrated_map[rec.slab_id],
                policy=pol,
                drift_report=drift_reports[rec.grade_code],
            )
            decisions.append(decision)

        return {
            "decisions": [d.to_dict() for d in decisions],
            "drift_reports": {k: v.to_dict() for k, v in drift_reports.items()},
            "priors": {k: v.to_dict() for k, v in priors.items()},
            "policy_tokens": {k: list(v) for k, v in active_tokens.items()},
        }

    def evaluate_batch(
        self,
        raw_records: Iterable[RawSlabObservation | dict[str, Any]],
        watermark_ts: float | None = None,
        knowledge_ts: float | None = None,
    ) -> dict[str, Any]:
        batch = self.ingestor.ingest_batch(raw_records, watermark_ts=watermark_ts)
        evaluated = self.evaluate_normalized(batch.accepted, knowledge_ts=knowledge_ts)
        evaluated["accepted_count"] = len(batch.accepted)
        evaluated["quarantined_count"] = len(batch.quarantined)
        evaluated["late_arrivals"] = batch.late_arrivals
        evaluated["quarantined"] = list(batch.quarantined)
        return evaluated

    def evaluate_stream_chunked(
        self,
        raw_records: Sequence[RawSlabObservation | dict[str, Any]],
        chunk_sizes: Sequence[int],
    ) -> dict[str, Any]:
        all_accepted: list[NormalizedSlabRecord] = []
        all_quarantined: list[dict[str, Any]] = []
        chunk_summaries_by_grade: dict[str, list[Any]] = {}
        cursor = 0
        total = len(raw_records)
        idx = 0

        while cursor < total:
            size = chunk_sizes[idx % len(chunk_sizes)] if chunk_sizes else total
            size = max(1, int(size))
            part = raw_records[cursor : cursor + size]
            cursor += size
            idx += 1
            res = self.ingestor.ingest_batch(part)
            all_accepted.extend(res.accepted)
            all_quarantined.extend(res.quarantined)
            for grade, grade_recs in res.by_grade.items():
                summary = self.moment_engine.summarize_records(
                    grade, [r.observed_values for r in grade_recs]
                )
                chunk_summaries_by_grade.setdefault(grade, []).append(summary)

        merged_moments = {
            grade: self.moment_engine.merge_chunks(chunks).to_dict()
            for grade, chunks in sorted(chunk_summaries_by_grade.items())
        }
        evaluated = self.evaluate_normalized(all_accepted)
        evaluated["accepted_count"] = len(all_accepted)
        evaluated["quarantined_count"] = len(all_quarantined)
        evaluated["merged_moments"] = merged_moments
        return evaluated

    def record_lab_feedback(self, record: LabFeedbackRecord) -> dict[str, Any]:
        saved = self.ledger.record_lab_feedback(record)
        pol = self._ensure_grade_policy(saved.grade_code)
        feedbacks = self.ledger.list_lab_feedback(saved.grade_code, include_retracted=True)
        report = self.drift_detector.evaluate_causal_window(
            policy=pol,
            window_end_ts=saved.event_ts,
            knowledge_ts=saved.arrival_ts,
            lab_feedbacks=feedbacks,
        )
        return {"feedback": saved.to_dict(), "drift_report": report.to_dict()}

    def retract_lab_feedback(
        self,
        feedback_id: str,
        retracted_ts: float,
        window_end_ts: float | None = None,
    ) -> dict[str, Any]:
        updated = self.ledger.retract_lab_feedback(feedback_id, retracted_ts)
        pol = self._ensure_grade_policy(updated.grade_code)
        feedbacks = self.ledger.list_lab_feedback(updated.grade_code, include_retracted=True)
        end_ts = float(window_end_ts) if window_end_ts is not None else updated.event_ts
        report = self.drift_detector.evaluate_causal_window(
            policy=pol,
            window_end_ts=end_ts,
            knowledge_ts=float(retracted_ts),
            lab_feedbacks=feedbacks,
        )
        return {"feedback": updated.to_dict(), "drift_report": report.to_dict()}

    def get_drift_status(
        self,
        grade_code: str,
        window_end_ts: float | None = None,
        knowledge_ts: float | None = None,
    ) -> dict[str, Any]:
        code = grade_code.strip().upper()
        pol = self._ensure_grade_policy(code)
        end_ts = float(window_end_ts) if window_end_ts is not None else time.time()
        know_ts = float(knowledge_ts) if knowledge_ts is not None else end_ts
        feedbacks = self.ledger.list_lab_feedback(code, include_retracted=True)
        report = self.drift_detector.evaluate_causal_window(
            policy=pol,
            window_end_ts=end_ts,
            knowledge_ts=know_ts,
            lab_feedbacks=feedbacks,
        )
        return report.to_dict()

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "slab_defect_calib",
            "ledger": self.ledger.ledger_health(),
            "active_policies": [p.to_dict() for p in self.ledger.list_active_policies()],
            "cache_invalidations": {
                "scaler": self.scaler.invalidation_count,
                "calibrator": self.calibrator.invalidation_count,
                "drift_detector": self.drift_detector.invalidation_count,
            },
        }
