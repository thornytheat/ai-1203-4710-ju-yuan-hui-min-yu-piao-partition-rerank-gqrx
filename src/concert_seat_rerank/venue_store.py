from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from concert_seat_rerank.seat_bias_estimator import (
    BiasModelSnapshot,
    PropensityRegistry,
    StaleBiasVersionError,
)


class VenueStateStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_file = Path(db_path)
        self._db_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()

    @property
    def db_file(self) -> Path:
        return self._db_file

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_file), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _create_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS showtime_pool_state (
                        slot_key INTEGER PRIMARY KEY CHECK (slot_key = 1),
                        snapshot_utc TEXT NOT NULL,
                        venue_name TEXT NOT NULL,
                        tickets_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS propensity_active_state (
                        slot_key INTEGER PRIMARY KEY CHECK (slot_key = 1),
                        model_version INTEGER NOT NULL,
                        updated_by TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        decay_gamma REAL NOT NULL,
                        min_propensity REAL NOT NULL,
                        slots_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS subsidy_campaign_state (
                        slot_key INTEGER PRIMARY KEY CHECK (slot_key = 1),
                        campaign_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS calibration_holdout_state (
                        slot_key INTEGER PRIMARY KEY CHECK (slot_key = 1),
                        holdout_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS performance_status_state (
                        performance_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
        finally:
            conn.close()

    def is_initialized(self) -> bool:
        conn = self._connect()
        try:
            p_cnt = int(conn.execute("SELECT COUNT(*) FROM showtime_pool_state").fetchone()[0])
            b_cnt = int(conn.execute("SELECT COUNT(*) FROM propensity_active_state").fetchone()[0])
            return p_cnt > 0 and b_cnt > 0
        finally:
            conn.close()

    def load_seed_files(
        self,
        *,
        tickets_path: Path,
        propensity_path: Path,
        subsidy_path: Path,
        calibration_path: Path,
        overwrite: bool = False,
    ) -> dict[str, object]:
        if self.is_initialized() and not overwrite:
            return self.pool_metrics()

        tickets_doc = json.loads(tickets_path.read_text(encoding="utf-8"))
        prop_doc = json.loads(propensity_path.read_text(encoding="utf-8"))
        subsidy_doc = json.loads(subsidy_path.read_text(encoding="utf-8"))
        cal_doc = json.loads(calibration_path.read_text(encoding="utf-8"))

        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM showtime_pool_state")
                conn.execute(
                    """
                    INSERT INTO showtime_pool_state (slot_key, snapshot_utc, venue_name, tickets_json)
                    VALUES (1, ?, ?, ?)
                    """,
                    (
                        str(tickets_doc["snapshot_utc"]),
                        str(tickets_doc.get("venue_name", "城市大剧院")),
                        json.dumps(tickets_doc.get("tickets", []), ensure_ascii=False),
                    ),
                )

                conn.execute("DELETE FROM propensity_active_state")
                conn.execute(
                    """
                    INSERT INTO propensity_active_state (
                        slot_key, model_version, updated_by, updated_at,
                        decay_gamma, min_propensity, slots_json
                    ) VALUES (1, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(prop_doc.get("model_version", 1)),
                        str(prop_doc.get("updated_by", "seed")),
                        str(prop_doc.get("updated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))),
                        float(prop_doc.get("decay_gamma", 0.72)),
                        float(prop_doc.get("min_propensity", 0.14)),
                        json.dumps(prop_doc.get("slot_propensities", {}), ensure_ascii=False, sort_keys=True),
                    ),
                )

                conn.execute("DELETE FROM subsidy_campaign_state")
                conn.execute(
                    "INSERT INTO subsidy_campaign_state (slot_key, campaign_json) VALUES (1, ?)",
                    (json.dumps(subsidy_doc, ensure_ascii=False, sort_keys=True),),
                )

                conn.execute("DELETE FROM calibration_holdout_state")
                conn.execute(
                    "INSERT INTO calibration_holdout_state (slot_key, holdout_json) VALUES (1, ?)",
                    (json.dumps(cal_doc, ensure_ascii=False, sort_keys=True),),
                )
        finally:
            conn.close()

        return self.pool_metrics()

    def fetch_ticket_pool_doc(self) -> tuple[str, str, list[dict[str, object]]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT snapshot_utc, venue_name, tickets_json FROM showtime_pool_state WHERE slot_key = 1"
            ).fetchone()
            if row is None:
                return "", "", []
            return str(row["snapshot_utc"]), str(row["venue_name"]), json.loads(str(row["tickets_json"]))
        finally:
            conn.close()

    def fetch_propensity_registry(self) -> PropensityRegistry:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT model_version, updated_by, updated_at, decay_gamma, min_propensity, slots_json
                FROM propensity_active_state WHERE slot_key = 1
                """
            ).fetchone()
            if row is None:
                return PropensityRegistry()
            slot_map = BiasModelSnapshot.slot_map_from_mapping(json.loads(str(row["slots_json"])))
            return PropensityRegistry(
                model_version=int(row["model_version"]),
                decay_gamma=float(row["decay_gamma"]),
                min_propensity=float(row["min_propensity"]),
                slot_propensities=slot_map,
                updated_by=str(row["updated_by"]),
                updated_at=str(row["updated_at"]),
            )
        finally:
            conn.close()

    def commit_propensity_revision(
        self,
        *,
        expected_version: int,
        slot_updates: Mapping[int, float] | None = None,
        decay_gamma: float | None = None,
        min_propensity: float | None = None,
        updated_by: str = "boxoffice_ops",
    ) -> BiasModelSnapshot:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT model_version, updated_by, updated_at, decay_gamma, min_propensity, slots_json
                FROM propensity_active_state WHERE slot_key = 1
                """
            ).fetchone()
            if row is None:
                conn.rollback()
                raise StaleBiasVersionError(expected_version=expected_version, active_version=0)

            active_ver = int(row["model_version"])
            if active_ver != expected_version:
                conn.rollback()
                raise StaleBiasVersionError(expected_version=expected_version, active_version=active_ver)

            slot_map = BiasModelSnapshot.slot_map_from_mapping(json.loads(str(row["slots_json"])))
            registry = PropensityRegistry(
                model_version=active_ver,
                decay_gamma=float(row["decay_gamma"]),
                min_propensity=float(row["min_propensity"]),
                slot_propensities=slot_map,
                updated_by=str(row["updated_by"]),
                updated_at=str(row["updated_at"]),
            )
            new_snap = registry.publish_revision(
                expected_version=expected_version,
                slot_updates=slot_updates,
                decay_gamma=decay_gamma,
                min_propensity=min_propensity,
                updated_by=updated_by,
            )
            cursor = conn.execute(
                """
                UPDATE propensity_active_state
                SET model_version = ?, updated_by = ?, updated_at = ?,
                    decay_gamma = ?, min_propensity = ?, slots_json = ?
                WHERE slot_key = 1 AND model_version = ?
                """,
                (
                    new_snap.model_version,
                    new_snap.updated_by,
                    new_snap.updated_at,
                    new_snap.decay_gamma,
                    new_snap.min_propensity,
                    json.dumps(
                        {str(k): v for k, v in new_snap.slot_propensities},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                conn.rollback()
                raise StaleBiasVersionError(expected_version=expected_version, active_version=active_ver)
            conn.commit()
            return new_snap
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def fetch_subsidy_campaign(self) -> dict[str, object]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT campaign_json FROM subsidy_campaign_state WHERE slot_key = 1"
            ).fetchone()
            return json.loads(str(row["campaign_json"])) if row is not None else {}
        finally:
            conn.close()

    def fetch_calibration_holdout(self) -> dict[str, object]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT holdout_json FROM calibration_holdout_state WHERE slot_key = 1"
            ).fetchone()
            return json.loads(str(row["holdout_json"])) if row is not None else {}
        finally:
            conn.close()

    def append_pool_tickets(self, raw_rows: Sequence[Mapping[str, object]]) -> int:
        """Merge returned/refunded ticket rows into the live pool exactly once.

        Pool state is live inventory, not the ledger: the immutable batch
        snapshots remain untouched, so a refund can never rewrite history.
        """
        rows_to_merge = [dict(r) for r in raw_rows if str(r.get("ticket_id", "")).strip()]
        if not rows_to_merge:
            return 0
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT snapshot_utc, venue_name, tickets_json FROM showtime_pool_state WHERE slot_key = 1"
            ).fetchone()
            if row is None:
                return 0
            existing = json.loads(str(row["tickets_json"]))
            existing_ids = {str(t.get("ticket_id", "")) for t in existing}
            added = [r for r in rows_to_merge if str(r.get("ticket_id")) not in existing_ids]
            if not added:
                return 0
            merged = existing + added
            with conn:
                conn.execute(
                    "UPDATE showtime_pool_state SET tickets_json = ? WHERE slot_key = 1",
                    (json.dumps(merged, ensure_ascii=False, sort_keys=True),),
                )
            return len(added)
        finally:
            conn.close()

    def fetch_performance_statuses(self) -> dict[str, str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT performance_id, status FROM performance_status_state").fetchall()
            return {str(r["performance_id"]): str(r["status"]) for r in rows}
        finally:
            conn.close()

    def upsert_performance_status(self, statuses: Mapping[str, str]) -> None:
        if not statuses:
            return
        updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = self._connect()
        try:
            with conn:
                for performance_id, status in statuses.items():
                    conn.execute(
                        """
                        INSERT INTO performance_status_state (performance_id, status, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(performance_id) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at
                        """,
                        (str(performance_id), str(status), updated_at),
                    )
        finally:
            conn.close()

    def pool_metrics(self) -> dict[str, object]:
        conn = self._connect()
        try:
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            pool_row = conn.execute(
                "SELECT snapshot_utc, venue_name, tickets_json FROM showtime_pool_state WHERE slot_key = 1"
            ).fetchone()
            prop_row = conn.execute(
                "SELECT model_version, updated_by, decay_gamma FROM propensity_active_state WHERE slot_key = 1"
            ).fetchone()
            raw_count = len(json.loads(str(pool_row["tickets_json"]))) if pool_row else 0
            return {
                "db_path": str(self._db_file),
                "journal_mode": mode,
                "venue_name": str(pool_row["venue_name"]) if pool_row else "",
                "snapshot_utc": str(pool_row["snapshot_utc"]) if pool_row else "",
                "raw_ticket_count": raw_count,
                "bias_model_version": int(prop_row["model_version"]) if prop_row else 0,
                "bias_updated_by": str(prop_row["updated_by"]) if prop_row else "",
            }
        finally:
            conn.close()
