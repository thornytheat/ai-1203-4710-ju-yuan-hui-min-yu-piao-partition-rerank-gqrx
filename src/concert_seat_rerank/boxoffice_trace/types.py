from __future__ import annotations

from typing import Mapping, NamedTuple, Tuple


class BoxOfficeTraceError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def serialize(self) -> dict[str, str]:
        return {"error_code": self.code, "message": self.message}


class BatchPaginationError(BoxOfficeTraceError):
    """Caller-fixable pagination problem (bad cursor, bad page size, unknown batch)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)


class BatchLedgerEntry(NamedTuple):
    batch_id: str
    run_id: str
    created_at: str
    reference_utc_iso: str
    pool_digest: str
    bias_model_version: int
    bias_model_digest: str
    policy_digest: str
    page_size: int
    created_request_id: str
    snapshot_entries: Tuple[Mapping[str, object], ...]

    def as_record(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "reference_utc_iso": self.reference_utc_iso,
            "pool_digest": self.pool_digest,
            "bias_model_version": self.bias_model_version,
            "bias_model_digest": self.bias_model_digest,
            "policy_digest": self.policy_digest,
            "page_size": self.page_size,
            "created_request_id": self.created_request_id,
            "snapshot_entry_count": len(self.snapshot_entries),
            "snapshot_entry_ids": [str(e.get("ticket_id", "")) for e in self.snapshot_entries],
        }


class RankingLedgerEntry(NamedTuple):
    run_id: str
    recorded_at: str
    reference_utc_iso: str
    pool_digest: str
    bias_model_version: int
    bias_model_digest: str
    policy_digest: str
    status: str
    selected_count: int
    ood_rejected_count: int
    quarantined_count: int
    budget_conserved: bool
    quota_conserved: bool
    tier_distribution: Mapping[str, int]
    payload: Mapping[str, object]

    def as_record(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "recorded_at": self.recorded_at,
            "reference_utc_iso": self.reference_utc_iso,
            "pool_digest": self.pool_digest,
            "bias_model_version": self.bias_model_version,
            "bias_model_digest": self.bias_model_digest,
            "policy_digest": self.policy_digest,
            "status": self.status,
            "selected_count": self.selected_count,
            "ood_rejected_count": self.ood_rejected_count,
            "quarantined_count": self.quarantined_count,
            "budget_conserved": self.budget_conserved,
            "quota_conserved": self.quota_conserved,
            "tier_distribution": dict(self.tier_distribution),
            "payload": dict(self.payload),
        }


class PageReceipt(NamedTuple):
    batch_id: str
    page_no: int
    page_size: int
    is_replay: bool
    request_id: str
    request_digest: str
    ledger_action: str
    selected: Tuple[Mapping[str, object], ...]
    withdrawn: Tuple[Mapping[str, str], ...]
    next_cursor: str | None
    has_more: bool
    start_index: int
    next_index: int
    remaining_available: int
    batch_snapshot_ids: Tuple[str, ...]
    fresh_refund_candidates: Tuple[Mapping[str, object], ...]
    decision: Mapping[str, object]

    def as_record(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "page_no": self.page_no,
            "page_size": self.page_size,
            "is_replay": self.is_replay,
            "request_id": self.request_id,
            "request_digest": self.request_digest,
            "ledger_action": self.ledger_action,
            "selected_count": len(self.selected),
            "selected": [dict(item) for item in self.selected],
            "withdrawn": [dict(item) for item in self.withdrawn],
            "next_cursor": self.next_cursor,
            "has_more": self.has_more,
            "start_index": self.start_index,
            "next_index": self.next_index,
            "remaining_available": self.remaining_available,
            "batch_snapshot_ids": list(self.batch_snapshot_ids),
            "fresh_refund_candidates": [dict(item) for item in self.fresh_refund_candidates],
            "decision": dict(self.decision),
        }


class ExportSealReceipt(NamedTuple):
    output_path: str
    exported_at: str
    run_count: int
    latest_bias_version: int
    journal_mode: str
    sha256_seal: str

    def as_record(self) -> dict[str, object]:
        return {
            "output_path": self.output_path,
            "exported_at": self.exported_at,
            "run_count": self.run_count,
            "latest_bias_version": self.latest_bias_version,
            "journal_mode": self.journal_mode,
            "sha256_seal": self.sha256_seal,
        }


class TraceOverview(NamedTuple):
    db_path: str
    journal_mode: str
    total_runs: int
    total_bias_snapshots: int
    latest_bias_version: int
    recent_run_ids: Tuple[str, ...]
    total_batches: int = 0

    def as_record(self) -> dict[str, object]:
        return {
            "db_path": self.db_path,
            "journal_mode": self.journal_mode,
            "total_runs": self.total_runs,
            "total_bias_snapshots": self.total_bias_snapshots,
            "latest_bias_version": self.latest_bias_version,
            "recent_run_ids": list(self.recent_run_ids),
            "total_batches": self.total_batches,
        }
