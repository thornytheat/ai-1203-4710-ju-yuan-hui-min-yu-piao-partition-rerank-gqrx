from __future__ import annotations

import base64
import json
from typing import Callable, Mapping, NamedTuple, Sequence

from .types import BatchPaginationError

CURSOR_VERSION = 1
WithdrawPredicate = Callable[[Mapping[str, object]], "str | None"]


class PageCursor(NamedTuple):
    """Opaque position inside one immutable rerank batch snapshot."""

    batch_id: str
    next_index: int
    page_no: int = 1

    def encode(self) -> str:
        payload = {"v": CURSOR_VERSION, "b": self.batch_id, "i": int(self.next_index), "n": int(self.page_no)}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, token: str) -> "PageCursor":
        cleaned = (token or "").strip()
        if not cleaned:
            raise BatchPaginationError("INVALID_CURSOR", "Cursor token is empty")
        padded = cleaned + "=" * (-len(cleaned) % 4)
        try:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BatchPaginationError("INVALID_CURSOR", f"Cursor token is not decodable: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("v") != CURSOR_VERSION:
            raise BatchPaginationError("INVALID_CURSOR", "Cursor version mismatch or malformed payload")
        batch_id = str(payload.get("b", "")).strip()
        if not batch_id:
            raise BatchPaginationError("INVALID_CURSOR", "Cursor is missing batch_id")
        next_index = int(payload.get("i", 0))
        if next_index < 0:
            raise BatchPaginationError("INVALID_CURSOR", "Cursor next_index must be >= 0")
        page_no = max(1, int(payload.get("n", 1)))
        return cls(batch_id=batch_id, next_index=next_index, page_no=page_no)


class PageSlice(NamedTuple):
    selected: tuple[dict[str, object], ...]
    withdrawn: tuple[dict[str, str], ...]
    next_cursor: PageCursor | None
    has_more: bool
    start_index: int
    next_index: int
    remaining_available: int

    def as_record(self) -> dict[str, object]:
        return {
            "selected_count": len(self.selected),
            "withdrawn_count": len(self.withdrawn),
            "has_more": self.has_more,
            "start_index": self.start_index,
            "next_index": self.next_index,
            "remaining_available": self.remaining_available,
        }


def _scan_next_available(
    entries: Sequence[Mapping[str, object]],
    start: int,
    withdraw_reason: WithdrawPredicate,
) -> int:
    """Count still-recommendable entries at or after ``start`` (skips withdrawn)."""
    return sum(1 for idx in range(max(0, start), len(entries)) if not withdraw_reason(entries[idx]))


def select_page(
    entries: Sequence[Mapping[str, object]],
    cursor: PageCursor,
    *,
    page_size: int,
    withdraw_reason: WithdrawPredicate,
) -> PageSlice:
    """Slice the next page out of an immutable batch snapshot.

    The snapshot is never mutated.  Entries whose performance has been
    cancelled / sold out, or whose curtain has already passed, are skipped and
    reported in ``withdrawn`` so the front desk knows why a slot disappeared.
    """
    if page_size <= 0:
        raise BatchPaginationError("INVALID_PAGE_SIZE", f"page_size must be positive, got {page_size}")
    total = len(entries)
    start_index = max(0, min(int(cursor.next_index), total))

    selected: list[dict[str, object]] = []
    withdrawn: list[dict[str, str]] = []
    idx = start_index
    while idx < total and len(selected) < page_size:
        entry = entries[idx]
        idx += 1
        reason = withdraw_reason(entry)
        if reason:
            withdrawn.append(
                {
                    "ticket_id": str(entry.get("ticket_id", "")),
                    "performance_id": str(entry.get("performance_id", "")),
                    "reason": reason,
                }
            )
            continue
        selected.append(dict(entry))

    next_index = idx
    remaining_available = _scan_next_available(entries, next_index, withdraw_reason)
    has_more = remaining_available > 0
    next_cursor = (
        PageCursor(batch_id=cursor.batch_id, next_index=next_index, page_no=cursor.page_no + 1)
        if has_more
        else None
    )
    return PageSlice(
        selected=tuple(selected),
        withdrawn=tuple(withdrawn),
        next_cursor=next_cursor,
        has_more=has_more,
        start_index=start_index,
        next_index=next_index,
        remaining_available=remaining_available,
    )


def first_available_entry(
    entries: Sequence[Mapping[str, object]],
    *,
    start_index: int,
    withdraw_reason: WithdrawPredicate,
) -> tuple[int, Mapping[str, object]] | None:
    """Return the next still-recommendable seat in batch order, if any."""
    total = len(entries)
    for idx in range(max(0, min(int(start_index), total)), total):
        entry = entries[idx]
        if withdraw_reason(entry):
            continue
        return idx, entry
    return None


def describe_decision(
    *,
    mode: str,
    basis_code: str,
    reasons: Sequence[str],
    next_unread: Mapping[str, object] | None,
    fresh_candidates: Sequence[Mapping[str, object]],
    ledger_action: str,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the explicit "why this batch / this page" receipt block."""
    record: dict[str, object] = {
        "mode": mode,
        "basis_code": basis_code,
        "basis": " ".join(reasons) if reasons else basis_code,
        "reasons": list(reasons),
        "next_unread_rank": int(next_unread.get("rank", 0)) if next_unread else None,
        "next_unread_ticket_id": str(next_unread.get("ticket_id", "")) if next_unread else None,
        "fresh_candidates": [dict(item) for item in fresh_candidates],
        "ledger_action": ledger_action,
    }
    if extra:
        record.update(dict(extra))
    return record
