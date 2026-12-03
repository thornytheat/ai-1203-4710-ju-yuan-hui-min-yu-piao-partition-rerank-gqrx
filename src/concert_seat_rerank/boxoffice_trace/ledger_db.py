from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from concert_seat_rerank.quota_conservation import BudgetAllocationPlan, IntegerQuotaPlan
from concert_seat_rerank.seat_bias_estimator import BiasModelSnapshot
from concert_seat_rerank.tier_diversity_packer import RerankOutcome

from .types import (
    BatchLedgerEntry,
    BoxOfficeTraceError,
    ExportSealReceipt,
    RankingLedgerEntry,
    TraceOverview,
)


def compute_envelope_sha256(content: Mapping[str, object]) -> str:
    canonical = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_trace_export(export_path: str | Path) -> tuple[bool, str]:
    file_path = Path(export_path)
    if not file_path.exists():
        return False, "EXPORT_FILE_MISSING"
    try:
        envelope = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"MALFORMED_EXPORT:{exc}"
    seal = str(envelope.get("sha256_seal", ""))
    ledger_body = envelope.get("ledger_body")
    if not seal or not isinstance(ledger_body, dict):
        return False, "MISSING_SEAL_OR_LEDGER_BODY"
    if compute_envelope_sha256(ledger_body) != seal:
        return False, "SEAL_VERIFICATION_FAILED"
    return True, "SEAL_VALID"


class BoxOfficeTraceLedger:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap_tables()

    def _open_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _bootstrap_tables(self) -> None:
        conn = self._open_db()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS boxoffice_rerank_runs (
                        run_id TEXT PRIMARY KEY,
                        recorded_at TEXT NOT NULL,
                        reference_utc_iso TEXT NOT NULL,
                        pool_digest TEXT NOT NULL,
                        bias_model_version INTEGER NOT NULL,
                        bias_model_digest TEXT NOT NULL,
                        policy_digest TEXT NOT NULL,
                        status TEXT NOT NULL,
                        selected_count INTEGER NOT NULL,
                        ood_rejected_count INTEGER NOT NULL,
                        quarantined_count INTEGER NOT NULL,
                        budget_conserved INTEGER NOT NULL,
                        quota_conserved INTEGER NOT NULL,
                        tier_dist_json TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS propensity_version_archive (
                        model_version INTEGER PRIMARY KEY,
                        updated_by TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        model_digest TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS boxoffice_rerank_batches (
                        batch_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        reference_utc_iso TEXT NOT NULL,
                        pool_digest TEXT NOT NULL,
                        bias_model_version INTEGER NOT NULL,
                        bias_model_digest TEXT NOT NULL,
                        policy_digest TEXT NOT NULL,
                        page_size INTEGER NOT NULL,
                        created_request_id TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS boxoffice_batch_page_requests (
                        batch_id TEXT NOT NULL,
                        page_no INTEGER NOT NULL,
                        request_id TEXT NOT NULL,
                        request_digest TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        receipt_json TEXT NOT NULL,
                        PRIMARY KEY (batch_id, page_no, request_id)
                    );

                    CREATE TABLE IF NOT EXISTS boxoffice_refund_events (
                        ticket_id TEXT NOT NULL,
                        performance_id TEXT NOT NULL,
                        refunded_at_utc_iso TEXT NOT NULL,
                        verdict TEXT NOT NULL,
                        accepted INTEGER NOT NULL,
                        recorded_at TEXT NOT NULL,
                        PRIMARY KEY (ticket_id, performance_id, refunded_at_utc_iso)
                    );
                    """
                )
        finally:
            conn.close()

    def current_journal_mode(self) -> str:
        conn = self._open_db()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
        finally:
            conn.close()

    def archive_bias_snapshot(self, snap: BiasModelSnapshot) -> None:
        conn = self._open_db()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO propensity_version_archive
                        (model_version, updated_by, updated_at, model_digest, snapshot_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        snap.model_version,
                        snap.updated_by,
                        snap.updated_at,
                        snap.model_digest,
                        json.dumps(snap.as_record(), ensure_ascii=False, sort_keys=True),
                    ),
                )
        finally:
            conn.close()

    def append_rerank_run(
        self,
        *,
        reference_utc_iso: str,
        pool_digest: str,
        bias_snapshot: BiasModelSnapshot,
        rerank_outcome: RerankOutcome,
        budget_plan: BudgetAllocationPlan,
        quota_plan: IntegerQuotaPlan,
        quarantined_count: int,
        run_id: str | None = None,
    ) -> RankingLedgerEntry:
        resolved_run_id = run_id or f"BOX-{uuid.uuid4().hex[:12].upper()}"
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        full_payload = {
            "rerank": rerank_outcome.as_record(),
            "budget_allocation": budget_plan.as_record(),
            "quota_allocation": quota_plan.as_record(),
        }
        entry = RankingLedgerEntry(
            run_id=resolved_run_id,
            recorded_at=recorded_at,
            reference_utc_iso=reference_utc_iso,
            pool_digest=pool_digest,
            bias_model_version=bias_snapshot.model_version,
            bias_model_digest=bias_snapshot.model_digest,
            policy_digest=rerank_outcome.policy_digest,
            status=rerank_outcome.status.value,
            selected_count=len(rerank_outcome.ranked_seats),
            ood_rejected_count=len(rerank_outcome.ood_rejected_ids),
            quarantined_count=int(quarantined_count),
            budget_conserved=budget_plan.conserved,
            quota_conserved=quota_plan.conserved,
            tier_distribution=dict(rerank_outcome.tier_distribution),
            payload=full_payload,
        )

        conn = self._open_db()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO boxoffice_rerank_runs (
                        run_id, recorded_at, reference_utc_iso, pool_digest,
                        bias_model_version, bias_model_digest, policy_digest,
                        status, selected_count, ood_rejected_count, quarantined_count,
                        budget_conserved, quota_conserved, tier_dist_json, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.run_id,
                        entry.recorded_at,
                        entry.reference_utc_iso,
                        entry.pool_digest,
                        entry.bias_model_version,
                        entry.bias_model_digest,
                        entry.policy_digest,
                        entry.status,
                        entry.selected_count,
                        entry.ood_rejected_count,
                        entry.quarantined_count,
                        1 if entry.budget_conserved else 0,
                        1 if entry.quota_conserved else 0,
                        json.dumps(dict(entry.tier_distribution), ensure_ascii=False, sort_keys=True),
                        json.dumps(entry.as_record(), ensure_ascii=False, sort_keys=True),
                    ),
                )
        finally:
            conn.close()
        return entry

    def fetch_run(self, run_id: str) -> dict[str, object] | None:
        conn = self._open_db()
        try:
            row = conn.execute(
                "SELECT payload_json FROM boxoffice_rerank_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return json.loads(str(row["payload_json"])) if row is not None else None
        finally:
            conn.close()

    def create_batch(self, entry: BatchLedgerEntry) -> BatchLedgerEntry:
        conn = self._open_db()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO boxoffice_rerank_batches (
                        batch_id, run_id, created_at, reference_utc_iso, pool_digest,
                        bias_model_version, bias_model_digest, policy_digest,
                        page_size, created_request_id, snapshot_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.batch_id,
                        entry.run_id,
                        entry.created_at,
                        entry.reference_utc_iso,
                        entry.pool_digest,
                        entry.bias_model_version,
                        entry.bias_model_digest,
                        entry.policy_digest,
                        entry.page_size,
                        entry.created_request_id,
                        json.dumps(list(entry.snapshot_entries), ensure_ascii=False, sort_keys=True),
                    ),
                )
        finally:
            conn.close()
        return entry

    def fetch_batch(self, batch_id: str) -> BatchLedgerEntry | None:
        conn = self._open_db()
        try:
            row = conn.execute(
                "SELECT * FROM boxoffice_rerank_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            return self._batch_entry_from_row(row) if row is not None else None
        finally:
            conn.close()

    def fetch_batch_by_create_request(self, request_id: str) -> BatchLedgerEntry | None:
        conn = self._open_db()
        try:
            row = conn.execute(
                "SELECT * FROM boxoffice_rerank_batches WHERE created_request_id = ? ORDER BY created_at ASC LIMIT 1",
                (request_id,),
            ).fetchone()
            return self._batch_entry_from_row(row) if row is not None else None
        finally:
            conn.close()

    @staticmethod
    def _batch_entry_from_row(row: sqlite3.Row) -> BatchLedgerEntry:
        return BatchLedgerEntry(
            batch_id=str(row["batch_id"]),
            run_id=str(row["run_id"]),
            created_at=str(row["created_at"]),
            reference_utc_iso=str(row["reference_utc_iso"]),
            pool_digest=str(row["pool_digest"]),
            bias_model_version=int(row["bias_model_version"]),
            bias_model_digest=str(row["bias_model_digest"]),
            policy_digest=str(row["policy_digest"]),
            page_size=int(row["page_size"]),
            created_request_id=str(row["created_request_id"]),
            snapshot_entries=tuple(json.loads(str(row["snapshot_json"]))),
        )

    def fetch_page_request(self, *, batch_id: str, page_no: int, request_id: str) -> dict[str, object] | None:
        conn = self._open_db()
        try:
            row = conn.execute(
                """
                SELECT receipt_json FROM boxoffice_batch_page_requests
                WHERE batch_id = ? AND page_no = ? AND request_id = ?
                """,
                (batch_id, int(page_no), request_id),
            ).fetchone()
            return json.loads(str(row["receipt_json"])) if row is not None else None
        finally:
            conn.close()

    def record_page_request(
        self,
        *,
        batch_id: str,
        page_no: int,
        request_id: str,
        request_digest: str,
        receipt: dict[str, object],
    ) -> None:
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = self._open_db()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO boxoffice_batch_page_requests (
                        batch_id, page_no, request_id, request_digest, recorded_at, receipt_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        int(page_no),
                        request_id,
                        request_digest,
                        recorded_at,
                        json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                    ),
                )
        finally:
            conn.close()

    def record_refund_event(
        self,
        *,
        ticket_id: str,
        performance_id: str,
        refunded_at_utc_iso: str,
        verdict: str,
        accepted: bool,
    ) -> bool:
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = self._open_db()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO boxoffice_refund_events (
                        ticket_id, performance_id, refunded_at_utc_iso, verdict, accepted, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (ticket_id, performance_id, refunded_at_utc_iso, verdict, 1 if accepted else 0, recorded_at),
                )
                return cursor.rowcount == 1
        finally:
            conn.close()

    def fetch_accepted_refunds(self, *, since_utc_iso: str) -> list[dict[str, object]]:
        conn = self._open_db()
        try:
            rows = conn.execute(
                """
                SELECT ticket_id, performance_id, refunded_at_utc_iso, recorded_at
                FROM boxoffice_refund_events
                WHERE accepted = 1 AND recorded_at >= ?
                ORDER BY recorded_at ASC, ticket_id ASC
                """,
                (since_utc_iso,),
            ).fetchall()
            return [
                {
                    "ticket_id": str(r["ticket_id"]),
                    "performance_id": str(r["performance_id"]),
                    "refunded_at_utc_iso": str(r["refunded_at_utc_iso"]),
                    "recorded_at": str(r["recorded_at"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def recent_runs(self, *, limit: int = 15) -> list[dict[str, object]]:
        conn = self._open_db()
        try:
            rows = conn.execute(
                """
                SELECT payload_json FROM boxoffice_rerank_runs
                ORDER BY recorded_at DESC, run_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [json.loads(str(row["payload_json"])) for row in rows]
        finally:
            conn.close()

    def overview(self) -> TraceOverview:
        conn = self._open_db()
        try:
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            total_runs = int(conn.execute("SELECT COUNT(*) FROM boxoffice_rerank_runs").fetchone()[0])
            total_batches = int(conn.execute("SELECT COUNT(*) FROM boxoffice_rerank_batches").fetchone()[0])
            total_bias = int(conn.execute("SELECT COUNT(*) FROM propensity_version_archive").fetchone()[0])
            max_v_row = conn.execute("SELECT MAX(model_version) FROM propensity_version_archive").fetchone()
            latest_v = int(max_v_row[0]) if max_v_row and max_v_row[0] is not None else 0
            if latest_v == 0:
                run_v = conn.execute("SELECT MAX(bias_model_version) FROM boxoffice_rerank_runs").fetchone()
                latest_v = int(run_v[0]) if run_v and run_v[0] is not None else 0
            recents = conn.execute(
                "SELECT run_id FROM boxoffice_rerank_runs ORDER BY recorded_at DESC, run_id DESC LIMIT 10"
            ).fetchall()
            return TraceOverview(
                db_path=str(self._db_path),
                journal_mode=mode,
                total_runs=total_runs,
                total_bias_snapshots=total_bias,
                latest_bias_version=latest_v,
                recent_run_ids=tuple(str(r["run_id"]) for r in recents),
                total_batches=total_batches,
            )
        finally:
            conn.close()

    def dump_atomic_json(self, destination: str | Path) -> ExportSealReceipt:
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        conn = self._open_db()
        try:
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            run_rows = conn.execute(
                "SELECT payload_json FROM boxoffice_rerank_runs ORDER BY recorded_at ASC, run_id ASC"
            ).fetchall()
            bias_rows = conn.execute(
                "SELECT snapshot_json FROM propensity_version_archive ORDER BY model_version ASC"
            ).fetchall()
        finally:
            conn.close()

        runs = [json.loads(str(r["payload_json"])) for r in run_rows]
        bias_versions = [json.loads(str(r["snapshot_json"])) for r in bias_rows]
        latest_ver = bias_versions[-1]["model_version"] if bias_versions else (
            max((int(r["bias_model_version"]) for r in runs), default=0)
        )
        ledger_body = {
            "exported_at": exported_at,
            "journal_mode": mode,
            "latest_bias_version": latest_ver,
            "propensity_versions": bias_versions,
            "rerank_runs": runs,
        }
        seal = compute_envelope_sha256(ledger_body)
        envelope = {
            "format_tag": "concert-boxoffice-trace-v1",
            "sha256_seal": seal,
            "ledger_body": ledger_body,
        }

        fd, tmp_file = tempfile.mkstemp(dir=str(dest_path.parent), prefix=".trace_", suffix=".json.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(envelope, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_file, dest_path)
        except Exception as exc:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
            raise BoxOfficeTraceError("ATOMIC_EXPORT_FAILED", f"Failed to write trace JSON: {exc}") from exc

        return ExportSealReceipt(
            output_path=str(dest_path),
            exported_at=exported_at,
            run_count=len(runs),
            latest_bias_version=latest_ver,
            journal_mode=mode,
            sha256_seal=seal,
        )
