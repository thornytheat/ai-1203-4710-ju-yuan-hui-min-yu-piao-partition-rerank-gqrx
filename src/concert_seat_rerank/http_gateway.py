from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlparse

from concert_seat_rerank.boxoffice_trace import BoxOfficeTraceError
from concert_seat_rerank.quota_conservation import QuotaAllocationError
from concert_seat_rerank.ranker_app import ConcertRerankApp, RuntimeConfigPaths
from concert_seat_rerank.seat_bias_estimator import BiasRegistryError, StaleBiasVersionError
from concert_seat_rerank.showtime_pool_ingest import TicketIngestError
from concert_seat_rerank.sightline_scorer import SightlineScorerError
from concert_seat_rerank.urgency_decay_model import UrgencyError


class BoxOfficeRouter:
    def __init__(self, app: ConcertRerankApp) -> None:
        self.app = app
        self._table: dict[
            tuple[str, str],
            Callable[[dict[str, object], dict[str, list[str]]], tuple[int, dict[str, object]]],
        ] = {
            ("GET", "/healthz"): self._healthz,
            ("GET", "/routes"): self._routes,
            ("GET", "/api/v1/pool"): self._pool_state,
            ("GET", "/api/v1/runs"): self._recent_runs,
            ("POST", "/api/v1/rerank"): self._post_rerank,
            ("POST", "/api/v1/propensity/publish"): self._post_publish_bias,
            ("POST", "/api/v1/traps/verify"): self._post_verify_traps,
        }

    def endpoints(self) -> list[dict[str, str]]:
        return [{"method": m, "path": p} for m, p in sorted(self._table.keys(), key=lambda x: (x[1], x[0]))]

    def handle(
        self,
        method: str,
        raw_url: str,
        payload: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        parsed = urlparse(raw_url)
        query = parse_qs(parsed.query)
        fn = self._table.get((method.upper(), parsed.path))
        if fn is None:
            return HTTPStatus.NOT_FOUND, {
                "ok": False,
                "error_code": "ENDPOINT_NOT_FOUND",
                "message": f"No handler registered for {method.upper()} {parsed.path}",
            }
        try:
            return fn(payload or {}, query)
        except StaleBiasVersionError as exc:
            return HTTPStatus.CONFLICT, {"ok": False, **exc.serialize()}
        except (
            TicketIngestError,
            BiasRegistryError,
            UrgencyError,
            SightlineScorerError,
            QuotaAllocationError,
        ) as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, **exc.serialize()}
        except BoxOfficeTraceError as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, **exc.serialize()}

    def _healthz(self, _body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        metrics = self.app.store.pool_metrics()
        return HTTPStatus.OK, {
            "ok": True,
            "service": "concert_seat_rerank",
            "journal_mode": metrics["journal_mode"],
            "bias_model_version": metrics["bias_model_version"],
        }

    def _routes(self, _body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        return HTTPStatus.OK, {"ok": True, "routes": self.endpoints()}

    def _pool_state(self, _body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        return HTTPStatus.OK, {
            "ok": True,
            "pool": self.app.store.pool_metrics(),
            "ledger": self.app.ledger.overview().as_record(),
        }

    def _recent_runs(self, _body: dict[str, object], query: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        raw_limit = query.get("limit", ["10"])[0]
        limit = max(1, min(50, int(raw_limit))) if raw_limit.isdigit() else 10
        return HTTPStatus.OK, {"ok": True, "runs": self.app.ledger.recent_runs(limit=limit)}

    def _post_rerank(self, body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        raw_tickets = body.get("tickets")
        if raw_tickets is not None and not isinstance(raw_tickets, list):
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error_code": "INVALID_TICKETS_PAYLOAD",
                "message": "Field 'tickets' must be a JSON list when provided",
            }
        ref_iso = str(body["reference_iso"]) if "reference_iso" in body else None
        top_k = int(body.get("top_k", 8))
        strict_caps = bool(body.get("strict_caps", True))
        outcome = self.app.run_rerank(
            raw_tickets=raw_tickets,
            reference_iso=ref_iso,
            top_k=top_k,
            strict_caps=strict_caps,
        )
        return HTTPStatus.OK, {"ok": True, **outcome}

    def _post_publish_bias(self, body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        if "expected_version" not in body:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error_code": "MISSING_EXPECTED_VERSION",
                "message": "expected_version is required for optimistic locking",
            }
        raw_updates = body.get("slot_updates")
        slot_updates: dict[int, float] = {}
        if isinstance(raw_updates, dict):
            slot_updates = {int(k): float(v) for k, v in raw_updates.items()}
        snap = self.app.publish_propensity(
            expected_version=int(body["expected_version"]),
            slot_updates=slot_updates or None,
            decay_gamma=float(body["decay_gamma"]) if "decay_gamma" in body else None,
            min_propensity=float(body["min_propensity"]) if "min_propensity" in body else None,
            updated_by=str(body.get("updated_by", "api_operator")),
        )
        return HTTPStatus.OK, {"ok": True, "bias_model": snap}

    def _post_verify_traps(self, _body: dict[str, object], _q: dict[str, list[str]]) -> tuple[int, dict[str, object]]:
        report = self.app.verify_all_traps()
        return HTTPStatus.OK, {"ok": bool(report["all_passed"]), **report}


def create_boxoffice_server(
    host: str,
    port: int,
    *,
    paths: RuntimeConfigPaths | None = None,
) -> ThreadingHTTPServer:
    resolved = paths or RuntimeConfigPaths.from_env()
    app = ConcertRerankApp(resolved)
    app.initialize_pool(overwrite=False)
    router = BoxOfficeRouter(app)

    class _GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _write_json(self, code: int, body: dict[str, object]) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _parse_body(self) -> dict[str, object]:
            raw_len = self.headers.get("Content-Length", "0")
            length = int(raw_len) if raw_len.isdigit() else 0
            if length <= 0:
                return {}
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("HTTP JSON payload must be an object")
            return data

        def do_GET(self) -> None:
            status_code, resp = router.handle("GET", self.path)
            self._write_json(status_code, resp)

        def do_POST(self) -> None:
            try:
                body = self._parse_body()
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._write_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error_code": "INVALID_JSON", "message": str(exc)},
                )
                return
            status_code, resp = router.handle("POST", self.path, body)
            self._write_json(status_code, resp)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), _GatewayHandler)
