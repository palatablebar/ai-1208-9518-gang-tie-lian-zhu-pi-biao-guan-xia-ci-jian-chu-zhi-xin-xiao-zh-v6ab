"""Arbitrates slab scarfing grade balancing severe crack miss risk vs flame-scarfing yield loss."""

from __future__ import annotations

import hashlib
import time

from slab_defect_calib.grade_robust_scaler.contracts import ScaledSlabFeatures
from slab_defect_calib.mill_drift_detector.contracts import DriftSeverity, HeatDriftReport
from slab_defect_calib.score_logit_calibrator.contracts import CalibratedSlabScore
from slab_defect_calib.slab_policy_ledger.contracts import DecisionSnapshotRecord, GradePolicyVersion
from slab_defect_calib.slab_policy_ledger.service import SlabPolicyLedger

from .contracts import (
    ActionCostBreakdown,
    ArbiterCostProfile,
    ScarfingAction,
    ScarfingDecision,
)

SEVERE_DEFECT_CLASSES: frozenset[str] = frozenset(
    {"longitudinal_crack", "transverse_crack", "corner_crack"}
)


class ScarfingGradeArbiter:
    """Computes risk-balanced slab dispositions and atomically persists idempotent snapshots."""

    def __init__(
        self,
        ledger: SlabPolicyLedger,
        cost_profile: ArbiterCostProfile | None = None,
    ) -> None:
        self._ledger = ledger
        self._costs = cost_profile if cost_profile is not None else ArbiterCostProfile()
        self._costs.validate()

    def _effective_thresholds(
        self,
        policy: GradePolicyVersion,
        drift_severity: DriftSeverity,
    ) -> tuple[float, float, float]:
        if drift_severity is DriftSeverity.CRITICAL:
            delta = self._costs.drift_margin_tighten_crit
        elif drift_severity is DriftSeverity.WARNING:
            delta = self._costs.drift_margin_tighten_warn
        else:
            delta = 0.0

        spot = max(0.05, policy.spot_threshold - delta)
        full = max(spot + 0.08, policy.full_threshold - delta)
        scrap = max(full + 0.08, min(0.98, policy.scrap_threshold - 0.5 * delta))
        return spot, full, scrap

    def _compute_cost_breakdown(
        self,
        calibrated: CalibratedSlabScore,
        defect_class: str,
    ) -> ActionCostBreakdown:
        p_def = calibrated.calibrated_prob
        p_severe = calibrated.class_probs.get("severe_crack", p_def * 0.5)
        severity_mult = 1.35 if defect_class in SEVERE_DEFECT_CLASSES else 1.0
        miss_cost = self._costs.missed_crack_cost * severity_mult

        direct_cost = p_def * miss_cost + 0.30 * calibrated.uncertainty_band * miss_cost
        spot_cost = self._costs.spot_scarf_cost + (0.38 * p_severe + 0.12 * p_def) * miss_cost
        full_cost = self._costs.full_scarf_cost + 0.07 * p_severe * miss_cost
        review_cost = self._costs.review_hold_cost + 0.14 * p_def * miss_cost
        scrap_cost = self._costs.scrap_downgrade_cost * (1.0 - 0.12 * p_severe)

        return ActionCostBreakdown(
            direct_hot_charge=direct_cost,
            spot_scarf=spot_cost,
            full_surface_scarf=full_cost,
            hold_metallurgy_review=review_cost,
            scrap_downgrade=scrap_cost,
        )

    def _build_idempotency_key(
        self,
        slab_id: str,
        policy: GradePolicyVersion,
        payload_digest: str,
        drift_level: str,
    ) -> str:
        raw = f"{slab_id}|{policy.grade_code}|v{policy.version}|e{policy.policy_epoch}|{drift_level}|{payload_digest}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _action_cost(self, action: ScarfingAction, breakdown: ActionCostBreakdown) -> float:
        mapping = {
            ScarfingAction.DIRECT_HOT_CHARGE: breakdown.direct_hot_charge,
            ScarfingAction.SPOT_SCARF: breakdown.spot_scarf,
            ScarfingAction.FULL_SURFACE_SCARF: breakdown.full_surface_scarf,
            ScarfingAction.HOLD_METALLURGY_REVIEW: breakdown.hold_metallurgy_review,
            ScarfingAction.SCRAP_DOWNGRADE: breakdown.scrap_downgrade,
        }
        return mapping[action]

    def arbitrate(
        self,
        slab_id: str,
        heat_id: str,
        defect_class: str,
        payload_digest: str,
        scaled: ScaledSlabFeatures,
        calibrated: CalibratedSlabScore,
        policy: GradePolicyVersion,
        drift_report: HeatDriftReport | None = None,
    ) -> ScarfingDecision:
        if calibrated.policy_version != policy.version or calibrated.policy_epoch != policy.policy_epoch:
            raise ValueError("calibrated score policy version/epoch does not match active policy")
        if scaled.policy_version != policy.version or scaled.policy_epoch != policy.policy_epoch:
            raise ValueError("scaled features policy version/epoch does not match active policy")

        drift_sev = drift_report.severity if drift_report is not None else DriftSeverity.NORMAL
        spot_thr, full_thr, scrap_thr = self._effective_thresholds(policy, drift_sev)
        breakdown = self._compute_cost_breakdown(calibrated, defect_class)
        rationale: list[str] = []

        if drift_sev in (DriftSeverity.WARNING, DriftSeverity.CRITICAL):
            rationale.append(f"drift_tightened_thresholds:{drift_sev.value}")

        p = calibrated.calibrated_prob
        if calibrated.ood.is_ood:
            rationale.append("ood_blocks_direct_hot_charge")
            rationale.extend(calibrated.ood.reasons)
            if p >= scrap_thr and calibrated.class_probs.get("severe_crack", 0.0) >= 0.55:
                action = ScarfingAction.SCRAP_DOWNGRADE
                rationale.append("severe_crack_exceeds_scrap_threshold")
            else:
                action = ScarfingAction.HOLD_METALLURGY_REVIEW
        elif p >= scrap_thr:
            action = ScarfingAction.SCRAP_DOWNGRADE
            rationale.append("prob_exceeds_scrap_threshold")
        elif p >= full_thr:
            action = ScarfingAction.FULL_SURFACE_SCARF
            rationale.append("prob_exceeds_full_scarf_threshold")
        elif p >= spot_thr:
            if defect_class in SEVERE_DEFECT_CLASSES and breakdown.full_surface_scarf < breakdown.spot_scarf:
                action = ScarfingAction.FULL_SURFACE_SCARF
                rationale.append("severe_crack_cost_prefers_full_scarf")
            else:
                action = ScarfingAction.SPOT_SCARF
                rationale.append("prob_within_spot_scarf_band")
        else:
            if (
                defect_class in SEVERE_DEFECT_CLASSES
                and p >= spot_thr * 0.80
                and breakdown.spot_scarf < breakdown.direct_hot_charge
            ):
                action = ScarfingAction.SPOT_SCARF
                rationale.append("severe_crack_margin_guard")
            elif calibrated.uncertainty_band >= 0.28 and p >= spot_thr * 0.65:
                action = ScarfingAction.HOLD_METALLURGY_REVIEW
                rationale.append("high_uncertainty_borderline_hold")
            else:
                action = ScarfingAction.DIRECT_HOT_CHARGE
                rationale.append("qualified_within_yield_cost_budget")

        chosen_cost = self._action_cost(action, breakdown)
        idem_key = self._build_idempotency_key(slab_id, policy, payload_digest, drift_sev.value)
        snapshot = DecisionSnapshotRecord(
            idempotency_key=idem_key,
            slab_id=slab_id,
            heat_id=heat_id,
            grade_code=policy.grade_code,
            policy_version=policy.version,
            policy_epoch=policy.policy_epoch,
            action=action.value,
            calibrated_prob=p,
            is_ood=calibrated.ood.is_ood,
            drift_level=drift_sev.value,
            expected_cost=chosen_cost,
            payload_digest=payload_digest,
            recorded_ts=time.time(),
            details={
                "defect_class": defect_class,
                "rationale": rationale,
                "cost_breakdown": breakdown.to_dict(),
                "ood_reasons": list(calibrated.ood.reasons),
                "constant_channels": list(scaled.constant_channels),
                "stuck_channels": list(scaled.stuck_channels),
            },
        )
        persisted, created_new = self._ledger.record_decision_idempotent(snapshot)
        return ScarfingDecision(
            idempotency_key=persisted.idempotency_key,
            slab_id=persisted.slab_id,
            heat_id=persisted.heat_id,
            grade_code=persisted.grade_code,
            policy_version=persisted.policy_version,
            policy_epoch=persisted.policy_epoch,
            action=ScarfingAction(persisted.action),
            calibrated_prob=persisted.calibrated_prob,
            effective_spot_threshold=spot_thr,
            effective_full_threshold=full_thr,
            effective_scrap_threshold=scrap_thr,
            is_ood=persisted.is_ood,
            drift_level=persisted.drift_level,
            expected_cost=persisted.expected_cost,
            cost_breakdown=breakdown,
            rationale=tuple(persisted.details.get("rationale", rationale)),
            persisted_new=created_new,
        )
