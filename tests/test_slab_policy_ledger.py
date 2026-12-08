"""Unit tests for slab_policy_ledger."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from slab_defect_calib.slab_policy_ledger import (
    DecisionSnapshotRecord,
    LabFeedbackRecord,
    OptimisticLockConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
    PolicyStatus,
    SlabPolicyLedger,
)


class TestSlabPolicyLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ledger = SlabPolicyLedger(Path(self._tmp.name) / "ledger.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_req(self, grade: str = "Q355B", expected: int = 0, **overrides) -> PolicyPublishRequest:
        params = dict(
            grade_code=grade,
            expected_version=expected,
            temperature=1.2,
            slope=1.05,
            intercept=-0.3,
            spot_threshold=0.28,
            full_threshold=0.62,
            scrap_threshold=0.88,
            canary_ratio=0.0,
            activate_immediately=True,
            note="test",
        )
        params.update(overrides)
        return PolicyPublishRequest(**params)

    def test_wal_mode_enabled_and_bootstrap_idempotent(self) -> None:
        defaults = {
            "Q355B": {
                "temperature": 1.2,
                "slope": 1.05,
                "intercept": -0.3,
                "spot_threshold": 0.28,
                "full_threshold": 0.62,
                "scrap_threshold": 0.88,
            }
        }
        first = self.ledger.bootstrap_defaults(defaults)
        second = self.ledger.bootstrap_defaults(defaults)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 0)
        health = self.ledger.ledger_health()
        self.assertEqual(health["journal_mode"].lower(), "wal")
        self.assertEqual(health["policy_rows"], 1)

    def test_optimistic_lock_and_rollback_epoch_bump(self) -> None:
        v1 = self.ledger.publish_policy(self._base_req(expected=0, note="v1"))
        v2 = self.ledger.publish_policy(self._base_req(expected=1, temperature=1.0, note="v2"))
        self.assertEqual(v2.version, 2)
        self.assertGreater(v2.policy_epoch, v1.policy_epoch)

        # Stale expected_version=1 must fail with OptimisticLockConflictError
        with self.assertRaises(OptimisticLockConflictError):
            self.ledger.publish_policy(self._base_req(expected=1, note="stale write"))

        restored = self.ledger.rollback_policy("Q355B", target_version=1, reason="revert")
        self.assertEqual(restored.version, 1)
        self.assertEqual(restored.status, PolicyStatus.ACTIVE)
        self.assertGreater(restored.policy_epoch, v2.policy_epoch)

    def test_canary_routing_and_promotion(self) -> None:
        self.ledger.publish_policy(self._base_req(expected=0, note="v1"))
        canary = self.ledger.publish_policy(
            self._base_req(expected=1, activate_immediately=False, canary_ratio=0.5, note="canary v2")
        )
        self.assertEqual(canary.status, PolicyStatus.CANARY)

        routed_versions = {
            self.ledger.get_active_policy("Q355B", slab_key=f"SLAB-{i}").version for i in range(40)
        }
        self.assertEqual(routed_versions, {1, 2})

        promoted = self.ledger.promote_canary("Q355B", version=2)
        self.assertEqual(promoted.status, PolicyStatus.ACTIVE)
        self.assertEqual(self.ledger.get_active_policy("Q355B", slab_key="SLAB-0").version, 2)

    def test_decision_snapshot_idempotency_and_query_filters(self) -> None:
        snap = DecisionSnapshotRecord(
            idempotency_key="idem-001",
            slab_id="SLAB-99",
            heat_id="HEAT-5",
            grade_code="IF_AUTO",
            policy_version=1,
            policy_epoch=1,
            action="SPOT_SCARF",
            calibrated_prob=0.41,
            is_ood=False,
            drift_level="NORMAL",
            expected_cost=650.0,
            payload_digest="abc123",
            recorded_ts=1765000000.0,
            details={"note": "spot"},
        )
        rec1, created1 = self.ledger.record_decision_idempotent(snap)
        rec2, created2 = self.ledger.record_decision_idempotent(snap)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(rec1.idempotency_key, rec2.idempotency_key)

        found = self.ledger.query_decisions(grade_code="IF_AUTO", slab_id="SLAB-99")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].action, "SPOT_SCARF")

    def test_lab_feedback_visibility_and_retraction(self) -> None:
        fb = LabFeedbackRecord(
            feedback_id="FB-10",
            slab_id="SLAB-1",
            grade_code="Q355B",
            confirmed_defect=True,
            event_ts=1000.0,
            arrival_ts=2000.0,
            source_note="ut scan",
        )
        self.ledger.record_lab_feedback(fb)
        self.assertFalse(fb.is_visible_at(event_cutoff_ts=1200.0, knowledge_ts=1500.0))
        self.assertTrue(fb.is_visible_at(event_cutoff_ts=1200.0, knowledge_ts=2500.0))

        retracted = self.ledger.retract_lab_feedback("FB-10", retracted_ts=3000.0)
        self.assertFalse(retracted.is_visible_at(event_cutoff_ts=1200.0, knowledge_ts=3100.0))
        self.assertEqual(len(self.ledger.list_lab_feedback("Q355B", include_retracted=False)), 0)
        self.assertEqual(len(self.ledger.list_lab_feedback("Q355B", include_retracted=True)), 1)

    def test_missing_grade_and_invalid_thresholds_raise(self) -> None:
        with self.assertRaises(PolicyNotFoundError):
            self.ledger.get_active_policy("UNKNOWN_STEEL")
        with self.assertRaises(ValueError):
            self.ledger.publish_policy(
                self._base_req(expected=0, spot_threshold=0.7, full_threshold=0.5, scrap_threshold=0.9)
            )


if __name__ == "__main__":
    unittest.main()
