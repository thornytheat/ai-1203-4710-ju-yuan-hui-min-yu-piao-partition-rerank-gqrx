from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import NamedTuple, Tuple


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

    def as_record(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "performance_id": self.performance_id,
            "performance_title": self.performance_title,
            "raw_curtain_time": self.raw_curtain_time,
            "curtain_utc_iso": self.curtain_utc_iso,
            "utc_bucket_key": self.utc_bucket_key,
            "minutes_to_curtain": round(self.minutes_to_curtain, 3),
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

    def as_record(self) -> dict[str, object]:
        return {
            "reference_utc_iso": self.reference_utc_iso,
            "bucket_minutes": self.bucket_minutes,
            "pool_digest": self.pool_digest,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "bucket_counts": dict(self.bucket_counts),
            "quarantined": [q.as_record() for q in self.quarantined],
        }
