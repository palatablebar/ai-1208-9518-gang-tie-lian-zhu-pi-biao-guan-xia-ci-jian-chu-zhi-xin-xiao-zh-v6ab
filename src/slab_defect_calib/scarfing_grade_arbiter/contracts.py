"""Data contracts for continuous-casting slab scarfing disposition and cost arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class ScarfingAction(str, Enum):
    DIRECT_HOT_CHARGE = "DIRECT_HOT_CHARGE"
    SPOT_SCARF = "SPOT_SCARF"
    FULL_SURFACE_SCARF = "FULL_SURFACE_SCARF"
    HOLD_METALLURGY_REVIEW = "HOLD_METALLURGY_REVIEW"
    SCRAP_DOWNGRADE = "SCRAP_DOWNGRADE"


@dataclass(frozen=True)
class ArbiterCostProfile:
    missed_crack_cost: float = 9500.0
    spot_scarf_cost: float = 420.0
    full_scarf_cost: float = 1450.0
    scrap_downgrade_cost: float = 6200.0
    review_hold_cost: float = 780.0
    drift_margin_tighten_warn: float = 0.04
    drift_margin_tighten_crit: float = 0.10

    def validate(self) -> None:
        for name, val in (
            ("missed_crack_cost", self.missed_crack_cost),
            ("spot_scarf_cost", self.spot_scarf_cost),
            ("full_scarf_cost", self.full_scarf_cost),
            ("scrap_downgrade_cost", self.scrap_downgrade_cost),
            ("review_hold_cost", self.review_hold_cost),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not (0.0 <= self.drift_margin_tighten_warn <= self.drift_margin_tighten_crit < 0.35):
            raise ValueError("drift margin tighten values must satisfy 0 <= warn <= crit < 0.35")

    def to_dict(self) -> dict[str, Any]:
        return {
            "missed_crack_cost": self.missed_crack_cost,
            "spot_scarf_cost": self.spot_scarf_cost,
            "full_scarf_cost": self.full_scarf_cost,
            "scrap_downgrade_cost": self.scrap_downgrade_cost,
            "review_hold_cost": self.review_hold_cost,
            "drift_margin_tighten_warn": self.drift_margin_tighten_warn,
            "drift_margin_tighten_crit": self.drift_margin_tighten_crit,
        }


@dataclass(frozen=True)
class ActionCostBreakdown:
    direct_hot_charge: float
    spot_scarf: float
    full_surface_scarf: float
    hold_metallurgy_review: float
    scrap_downgrade: float

    def to_dict(self) -> dict[str, float]:
        return {
            ScarfingAction.DIRECT_HOT_CHARGE.value: round(self.direct_hot_charge, 4),
            ScarfingAction.SPOT_SCARF.value: round(self.spot_scarf, 4),
            ScarfingAction.FULL_SURFACE_SCARF.value: round(self.full_surface_scarf, 4),
            ScarfingAction.HOLD_METALLURGY_REVIEW.value: round(self.hold_metallurgy_review, 4),
            ScarfingAction.SCRAP_DOWNGRADE.value: round(self.scrap_downgrade, 4),
        }


@dataclass(frozen=True)
class ScarfingDecision:
    idempotency_key: str
    slab_id: str
    heat_id: str
    grade_code: str
    policy_version: int
    policy_epoch: int
    action: ScarfingAction
    calibrated_prob: float
    effective_spot_threshold: float
    effective_full_threshold: float
    effective_scrap_threshold: float
    is_ood: bool
    drift_level: str
    expected_cost: float
    cost_breakdown: ActionCostBreakdown
    rationale: tuple[str, ...] = field(default_factory=tuple)
    persisted_new: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "slab_id": self.slab_id,
            "heat_id": self.heat_id,
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "action": self.action.value,
            "calibrated_prob": self.calibrated_prob,
            "effective_spot_threshold": self.effective_spot_threshold,
            "effective_full_threshold": self.effective_full_threshold,
            "effective_scrap_threshold": self.effective_scrap_threshold,
            "is_ood": self.is_ood,
            "drift_level": self.drift_level,
            "expected_cost": round(self.expected_cost, 4),
            "cost_breakdown": self.cost_breakdown.to_dict(),
            "rationale": list(self.rationale),
            "persisted_new": self.persisted_new,
        }
