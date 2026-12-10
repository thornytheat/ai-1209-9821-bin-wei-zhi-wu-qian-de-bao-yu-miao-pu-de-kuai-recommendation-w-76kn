"""Standard-library ThreadingHTTPServer API for endangered nursery plot ranking."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from endemic_nursery_rank.botanic_wal_db import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
)
from endemic_nursery_rank.frost_risk_guard import StaleFrostPolicyError
from endemic_nursery_rank.pipeline import NurseryRankPipeline
from endemic_nursery_rank.plot_taxon_intake import PlotCandidate
from endemic_nursery_rank.site_score_accum import PolicyVersionFenceError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route table"},
    {
        "method": "POST",
        "path": "/api/v1/nursery/commit",
        "summary": "Submit nursery plot batch for causal intake, alignment, reduction, and WAL commit",
    },
    {
        "method": "GET",
        "path": "/api/v1/nursery/epochs",
        "summary": "Inspect active epoch checkpoint, commit ledger, and frost holds",
    },
    {
        "method": "POST",
        "path": "/api/v1/nursery/rollback",
        "summary": "Roll back nursery ledger to a historical epoch and bump policy version",
    },
    {
        "method": "POST",
        "path": "/api/v1/nursery/retract",
        "summary": "Retract a late/invalidated batch commit and reconcile exact residual totals",
    },
)


class NurseryHttpApp:
    """Testable HTTP dispatcher wrapping NurseryRankPipeline."""

    def __init__(self, pipeline: NurseryRankPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                epoch = self._pipeline.db.get_active_epoch()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "endemic_nursery_rank",
                    "active_epoch_id": epoch.epoch_id,
                    "policy_version": epoch.policy_version,
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/api/v1/nursery/epochs":
                return int(HTTPStatus.OK), self._pipeline.get_epochs_snapshot()

            if verb == "POST" and path == "/api/v1/nursery/commit":
                payload = self._decode_json(body_bytes)
                commit_key = str(payload["commit_key"])
                cutoff_ts = int(payload["season_cutoff_ts"])
                plots_raw = payload.get("plots", [])
                if not isinstance(plots_raw, list):
                    raise ValueError("plots must be a JSON array")
                candidates = [PlotCandidate.from_mapping(row) for row in plots_raw]
                expected_ver = payload.get("expected_policy_version")
                micro_bsz = int(payload.get("micro_batch_size", 4))
                result = self._pipeline.submit_batch(
                    commit_key=commit_key,
                    candidates=candidates,
                    season_cutoff_ts=cutoff_ts,
                    expected_policy_version=None if expected_ver is None else int(expected_ver),
                    micro_batch_size=micro_bsz,
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/nursery/rollback":
                payload = self._decode_json(body_bytes)
                target_epoch_id = int(payload["target_epoch_id"])
                reason = str(payload.get("reason", "http_rollback"))
                result = self._pipeline.rollback_epoch(
                    target_epoch_id=target_epoch_id,
                    reason=reason,
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/nursery/retract":
                payload = self._decode_json(body_bytes)
                commit_key = str(payload["commit_key"])
                expected_ver = payload.get("expected_policy_version")
                result = self._pipeline.retract_batch(
                    commit_key=commit_key,
                    expected_policy_version=None if expected_ver is None else int(expected_ver),
                )
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "message": f"No route for {verb} {path}",
            }
        except (
            OptimisticLockConflictError,
            IdempotencyConflictError,
            PolicyVersionFenceError,
            StaleFrostPolicyError,
        ) as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": type(exc).__name__,
                "message": str(exc),
            }
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": type(exc).__name__,
                "message": str(exc),
            }

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must be non-empty JSON")
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed


def create_http_server(
    host: str,
    port: int,
    pipeline: NurseryRankPipeline,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to NurseryHttpApp."""
    app = NurseryHttpApp(pipeline)

    class _NurseryRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _NurseryRequestHandler)
