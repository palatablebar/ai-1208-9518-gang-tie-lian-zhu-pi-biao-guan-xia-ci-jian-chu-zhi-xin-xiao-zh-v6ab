"""Standard-library ThreadingHTTPServer exposing calibration, policy, drift, and feedback endpoints."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from slab_defect_calib.coordinator import SlabCalibrationPipeline
from slab_defect_calib.slab_policy_ledger.contracts import (
    LabFeedbackRecord,
    OptimisticLockConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
)

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL health check"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/policies", "summary": "List active steel-grade calibration policies"},
    {"method": "GET", "path": "/api/v1/decisions", "summary": "Query persisted idempotent scarfing snapshots"},
    {"method": "GET", "path": "/api/v1/drift/status", "summary": "Query causal heat-window drift status"},
    {"method": "POST", "path": "/api/v1/slabs/evaluate", "summary": "Ingest, calibrate, and arbitrate slab batch"},
    {"method": "POST", "path": "/api/v1/policies/publish", "summary": "Publish grade policy version with optimistic lock"},
    {"method": "POST", "path": "/api/v1/policies/rollback", "summary": "Rollback grade policy and purge stale caches"},
    {"method": "POST", "path": "/api/v1/feedback", "summary": "Record or retract causal lab inspection feedback"},
)


class _SlabHttpHandler(BaseHTTPRequestHandler):
    pipeline: SlabCalibrationPipeline

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.pipeline.health_snapshot())
                return

            if path == "/routes":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "routes": [dict(r) for r in REGISTERED_ROUTES]},
                )
                return

            if path == "/api/v1/policies":
                grade_filter = query.get("grade_code", [None])[0]
                if grade_filter:
                    history = self.pipeline.ledger.get_policy_history(grade_filter.upper())
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "grade_code": grade_filter.upper(), "history": [p.to_dict() for p in history]},
                    )
                else:
                    active = self.pipeline.ledger.list_active_policies()
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "policies": [p.to_dict() for p in active]},
                    )
                return

            if path == "/api/v1/decisions":
                grade = query.get("grade_code", [None])[0]
                slab = query.get("slab_id", [None])[0]
                limit = int(query.get("limit", ["100"])[0])
                items = self.pipeline.ledger.query_decisions(
                    grade_code=grade.upper() if grade else None,
                    slab_id=slab,
                    limit=limit,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "count": len(items), "decisions": [d.to_dict() for d in items]},
                )
                return

            if path == "/api/v1/drift/status":
                grade = query.get("grade_code", ["Q355B"])[0]
                win_end_raw = query.get("window_end_ts", [None])[0]
                know_raw = query.get("knowledge_ts", [None])[0]
                report = self.pipeline.get_drift_status(
                    grade_code=grade,
                    window_end_ts=float(win_end_raw) if win_end_raw is not None else None,
                    knowledge_ts=float(know_raw) if know_raw is not None else None,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "drift": report})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown route: {path}"})
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()

            if path == "/api/v1/slabs/evaluate":
                records = body.get("records")
                if not isinstance(records, list):
                    raise ValueError("records must be a list of slab observation objects")
                watermark_ts = body.get("watermark_ts")
                knowledge_ts = body.get("knowledge_ts")
                result = self.pipeline.evaluate_batch(
                    raw_records=records,
                    watermark_ts=float(watermark_ts) if watermark_ts is not None else None,
                    knowledge_ts=float(knowledge_ts) if knowledge_ts is not None else None,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **result})
                return

            if path == "/api/v1/policies/publish":
                req = PolicyPublishRequest(
                    grade_code=str(body["grade_code"]).strip().upper(),
                    expected_version=int(body["expected_version"]),
                    temperature=float(body["temperature"]),
                    slope=float(body["slope"]),
                    intercept=float(body["intercept"]),
                    spot_threshold=float(body["spot_threshold"]),
                    full_threshold=float(body["full_threshold"]),
                    scrap_threshold=float(body["scrap_threshold"]),
                    feature_scales={str(k): float(v) for k, v in dict(body.get("feature_scales", {})).items()},
                    feature_offsets={str(k): float(v) for k, v in dict(body.get("feature_offsets", {})).items()},
                    canary_ratio=float(body.get("canary_ratio", 0.0)),
                    activate_immediately=bool(body.get("activate_immediately", True)),
                    note=str(body.get("note", "")),
                )
                res = self.pipeline.publish_policy(req)
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            if path == "/api/v1/policies/rollback":
                grade_code = str(body["grade_code"]).strip().upper()
                target_ver = body.get("target_version")
                reason = str(body.get("reason", "api rollback"))
                res = self.pipeline.rollback_policy(
                    grade_code=grade_code,
                    target_version=int(target_ver) if target_ver is not None else None,
                    reason=reason,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            if path == "/api/v1/feedback":
                action = str(body.get("action", "record")).strip().lower()
                if action == "retract":
                    feedback_id = str(body["feedback_id"])
                    retracted_ts = float(body.get("retracted_ts", time.time()))
                    win_end = body.get("window_end_ts")
                    res = self.pipeline.retract_lab_feedback(
                        feedback_id=feedback_id,
                        retracted_ts=retracted_ts,
                        window_end_ts=float(win_end) if win_end is not None else None,
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, **res})
                    return

                rec = LabFeedbackRecord(
                    feedback_id=str(body["feedback_id"]),
                    slab_id=str(body["slab_id"]),
                    grade_code=str(body["grade_code"]).strip().upper(),
                    confirmed_defect=bool(body["confirmed_defect"]),
                    event_ts=float(body["event_ts"]),
                    arrival_ts=float(body.get("arrival_ts", time.time())),
                    source_note=str(body.get("source_note", "")),
                )
                res = self.pipeline.record_lab_feedback(rec)
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown route: {path}"})
        except OptimisticLockConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_http_server(
    pipeline: SlabCalibrationPipeline,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    handler_cls = type(
        "BoundSlabHttpHandler",
        (_SlabHttpHandler,),
        {"pipeline": pipeline},
    )
    server = ThreadingHTTPServer((host, int(port)), handler_cls)
    server.daemon_threads = True
    return server
