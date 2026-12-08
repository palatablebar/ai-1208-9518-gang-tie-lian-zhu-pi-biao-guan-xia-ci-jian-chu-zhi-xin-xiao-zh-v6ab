"""Integration tests for CLI subcommands (demo, bench, fuzz) and live HTTP API server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from slab_defect_calib.coordinator import SlabCalibrationPipeline
from slab_defect_calib.http_api import create_http_server


def _run_cli(args: list[str], data_dir: str) -> tuple[int, dict]:
    project_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_root / "src")
    env["DATA_DIR"] = data_dir
    proc = subprocess.run(
        [sys.executable, "-m", "slab_defect_calib.cli", *args, "--data-dir", data_dir],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, payload


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.pipeline = SlabCalibrationPipeline(data_dir=Path(self._tmp.name) / "srv")
        self.server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._tmp.cleanup()

    def test_cli_demo_succeeds_with_rollback_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code, payload = _run_cli(["demo"], tmp_dir)
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertGreaterEqual(payload["accepted_count"], 20)
            self.assertEqual(payload["rollback_restored_version"], 1)
            self.assertEqual(payload["feedback_after_retract_lab_count"], 0)

    def test_cli_bench_completes_quickly_within_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code, payload = _run_cli(["bench", "--items", "200"], tmp_dir)
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["items"], 200)
            self.assertGreater(payload["throughput_items_per_sec"], 100.0)
            self.assertLess(payload["elapsed_seconds"], 2.0)
            self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_fuzz_verifies_split_and_permutation_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code, payload = _run_cli(["fuzz", "--seed", "19", "--iterations", "15"], tmp_dir)
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["invariants"]["permutation_equivalent"])
            self.assertTrue(payload["invariants"]["chunk_split_equivalent"])
            self.assertTrue(payload["invariants"]["extreme_logit_safe"])
            self.assertTrue(payload["invariants"]["malformed_quarantined"])

    def test_http_healthz_and_routes_endpoints(self) -> None:
        st_h, health = _http_json(f"{self.base_url}/healthz")
        self.assertEqual(st_h, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["ledger"]["journal_mode"].lower(), "wal")

        st_r, routes = _http_json(f"{self.base_url}/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/slabs/evaluate", paths)
        self.assertIn("/api/v1/policies/publish", paths)
        self.assertIn("/api/v1/policies/rollback", paths)

    def test_http_evaluate_decisions_and_drift_roundtrip(self) -> None:
        records = [
            {
                "slab_id": f"HTTP-SLAB-{i}",
                "heat_id": "HEAT-HTTP-1",
                "grade_code": "Q355B",
                "camera_id": "TOP_WIDE",
                "cast_ts": 1765000000.0 + i * 15.0,
                "ingest_ts": 1765000005.0 + i * 15.0,
                "raw_logit": -1.5 + 0.4 * i,
                "features": {
                    "crack_depth_mm": 0.4 + 0.3 * i,
                    "crack_length_mm": 20.0 + 15.0 * i,
                    "slab_temp_c": 950.0 + i,
                    "scale_thickness_um": 40.0 + i,
                    "illumination_lux": 14000.0,
                },
                "defect_class": "longitudinal_crack" if i >= 5 else "clean",
            }
            for i in range(8)
        ]
        st_eval, eval_res = _http_json(
            f"{self.base_url}/api/v1/slabs/evaluate",
            method="POST",
            body={"records": records},
        )
        self.assertEqual(st_eval, 200)
        self.assertTrue(eval_res["ok"])
        self.assertEqual(eval_res["accepted_count"], 8)

        st_dec, dec_res = _http_json(f"{self.base_url}/api/v1/decisions?grade_code=Q355B&limit=10")
        self.assertEqual(st_dec, 200)
        self.assertEqual(dec_res["count"], 8)

        st_drift, drift_res = _http_json(
            f"{self.base_url}/api/v1/drift/status?grade_code=Q355B&window_end_ts=1765000200"
        )
        self.assertEqual(st_drift, 200)
        self.assertEqual(drift_res["drift"]["sample_count"], 8)

    def test_http_policy_publish_optimistic_lock_rollback_and_feedback(self) -> None:
        st_p1, pols = _http_json(f"{self.base_url}/api/v1/policies")
        self.assertEqual(st_p1, 200)
        q_v1 = next(p for p in pols["policies"] if p["grade_code"] == "Q355B")

        pub_body = {
            "grade_code": "Q355B",
            "expected_version": q_v1["version"],
            "temperature": 1.1,
            "slope": 1.2,
            "intercept": -0.15,
            "spot_threshold": 0.24,
            "full_threshold": 0.55,
            "scrap_threshold": 0.84,
            "note": "api v2",
        }
        st_pub, pub_res = _http_json(f"{self.base_url}/api/v1/policies/publish", method="POST", body=pub_body)
        self.assertEqual(st_pub, 200)
        self.assertEqual(pub_res["policy"]["version"], 2)

        # Repeating same expected_version=1 must return HTTP 409 Conflict
        st_conflict, _ = _http_json(f"{self.base_url}/api/v1/policies/publish", method="POST", body=pub_body)
        self.assertEqual(st_conflict, 409)

        st_rb, rb_res = _http_json(
            f"{self.base_url}/api/v1/policies/rollback",
            method="POST",
            body={"grade_code": "Q355B", "target_version": 1, "reason": "test rollback"},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["policy"]["version"], 1)

        st_fb, fb_res = _http_json(
            f"{self.base_url}/api/v1/feedback",
            method="POST",
            body={
                "action": "record",
                "feedback_id": "FB-HTTP-1",
                "slab_id": "HTTP-SLAB-0",
                "grade_code": "Q355B",
                "confirmed_defect": True,
                "event_ts": 1765000000.0,
                "arrival_ts": 1765000500.0,
            },
        )
        self.assertEqual(st_fb, 200)
        self.assertEqual(fb_res["feedback"]["feedback_id"], "FB-HTTP-1")

        st_ret, ret_res = _http_json(
            f"{self.base_url}/api/v1/feedback",
            method="POST",
            body={
                "action": "retract",
                "feedback_id": "FB-HTTP-1",
                "retracted_ts": 1765000900.0,
            },
        )
        self.assertEqual(st_ret, 200)
        self.assertIsNotNone(ret_res["feedback"]["retracted_at"])


if __name__ == "__main__":
    unittest.main()
