from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import NamedTuple, Optional, Tuple


class IngestFaultCode(str, Enum):
    MISSING_TIMEZONE = "MISSING_TIMEZONE"
    MALFORMED_TIMESTAMP = "MALFORMED_TIMESTAMP"
    ALREADY_STARTED = "ALREADY_STARTED"
    INVALID_PRICE = "INVALID_PRICE"
    UNKNOWN_TIER = "UNKNOWN_TIER"
    UNKNOWN_FLOOR = "UNKNOWN_FLOOR"
    INVALID_SEAT_COUNT = "INVALID_SEAT_COUNT"
    MISSING_TICKET_ID = "MISSING_TICKET_ID"
    DUPLICATE_TICKET_ID = "DUPLICATE_TICKET_ID"
    INVALID_PERFORMANCE_STATUS = "INVALID_PERFORMANCE_STATUS"
    MISSING_PERFORMANCE_ID = "MISSING_PERFORMANCE_ID"


class PerformanceStatus(str, Enum):
    """Lifecycle status of a performance as observed by the box office."""

    ON_SALE = "ON_SALE"
    SOLD_OUT = "SOLD_OUT"
    CANCELLED = "CANCELLED"

    @property
    def removes_seats_from_recommendation(self) -> bool:
        return self in (PerformanceStatus.SOLD_OUT, PerformanceStatus.CANCELLED)


class RefundVerdict(str, Enum):
    """Outcome of validating a late/returned ticket record."""

    ACCEPTED = "ACCEPTED"
    REJECTED_CURTAIN_ALREADY_STARTED = "CURTAIN_ALREADY_STARTED"
    REJECTED_PERFORMANCE_CANCELLED = "PERFORMANCE_CANCELLED"
    REJECTED_INVALID_EVENT_TIME = "INVALID_REFUND_EVENT_TIME"
    REJECTED_INVALID_TICKET = "INVALID_TICKET"
    REJECTED_DUPLICATE = "DUPLICATE_REFUND"


class RefundValidation(NamedTuple):
    ticket_id: str
    performance_id: str
    refunded_at_utc_iso: str
    verdict: RefundVerdict
    detail: str
    curtain_utc_iso: Optional[str] = None
    seat: Optional["SeatTicket"] = None

    @property
    def accepted(self) -> bool:
        return self.verdict is RefundVerdict.ACCEPTED

    def as_record(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "performance_id": self.performance_id,
            "refunded_at_utc_iso": self.refunded_at_utc_iso,
            "verdict": self.verdict.value,
            "accepted": self.accepted,
            "detail": self.detail,
            "curtain_utc_iso": self.curtain_utc_iso,
        }


class TicketIngestError(ValueError):
    def __init__(self, fault_code: IngestFaultCode, detail: str, *, ticket_id: str = "") -> None:
        super().__init__(detail)
        self.fault_code = fault_code
        self.detail = detail
        self.ticket_id = ticket_id

    def serialize(self) -> dict[str, str]:
        return {
            "fault_code": self.fault_code.value,
            "ticket_id": self.ticket_id,
            "detail": self.detail,
        }


class SeatTicket(NamedTuple):
    ticket_id: str
    performance_id: str
    performance_title: str
    raw_curtain_time: str
    curtain_utc_iso: str
    utc_bucket_key: str
    minutes_to_curtain: float
    tier: str
    floor: str
    seat_label: str
    list_price: Decimal
    benefit_price: Decimal
    discount_ratio: float
    remaining_in_section: int
    exposure_slot: int
    sightline_features: Tuple[float, ...]
    performance_status: str = PerformanceStatus.ON_SALE.value
    ticket_origin: str = "POOL"

    def as_record(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "performance_id": self.performance_id,
            "performance_title": self.performance_title,
            "raw_curtain_time": self.raw_curtain_time,
            "curtain_utc_iso": self.curtain_utc_iso,
            "utc_bucket_key": self.utc_bucket_key,
            "minutes_to_curtain": round(self.minutes_to_curtain, 3),
            "performance_status": self.performance_status,
            "ticket_origin": self.ticket_origin,
            "tier": self.tier,
            "floor": self.floor,
            "seat_label": self.seat_label,
            "list_price": f"{self.list_price:.2f}",
            "benefit_price": f"{self.benefit_price:.2f}",
            "discount_ratio": round(self.discount_ratio, 4),
            "remaining_in_section": self.remaining_in_section,
            "exposure_slot": self.exposure_slot,
            "sightline_features": list(self.sightline_features),
        }


class QuarantinedTicket(NamedTuple):
    ticket_id: str
    fault_code: IngestFaultCode
    detail: str
    raw_curtain_time: str

    def as_record(self) -> dict[str, str]:
        return {
            "ticket_id": self.ticket_id,
            "fault_code": self.fault_code.value,
            "detail": self.detail,
            "raw_curtain_time": self.raw_curtain_time,
        }


class IngestBatchResult(NamedTuple):
    reference_utc_iso: str
    bucket_minutes: int
    pool_digest: str
    accepted: Tuple[SeatTicket, ...]
    quarantined: Tuple[QuarantinedTicket, ...]
    bucket_counts: dict[str, int]
    withdrawn_performances: Tuple[Tuple[str, str], ...] = ()

    def as_record(self) -> dict[str, object]:
        return {
            "reference_utc_iso": self.reference_utc_iso,
            "bucket_minutes": self.bucket_minutes,
            "pool_digest": self.pool_digest,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "bucket_counts": dict(self.bucket_counts),
            "quarantined": [q.as_record() for q in self.quarantined],
            "withdrawn_performances": [
                {"performance_id": pid, "reason": reason} for pid, reason in self.withdrawn_performances
            ],
        }
