from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Mapping, Sequence

from .types import (
    IngestBatchResult,
    IngestFaultCode,
    QuarantinedTicket,
    SeatTicket,
    TicketIngestError,
)

DEFAULT_TIERS: frozenset[str] = frozenset({"ORCHESTRA_A", "MEZZANINE_B", "BALCONY_C", "BOX_SIDE"})
DEFAULT_FLOORS: frozenset[str] = frozenset({"F1_STALLS", "F2_DRESS", "F3_GALLERY"})


def parse_utc_timestamp(raw_iso: str, *, ticket_id: str = "") -> datetime:
    cleaned = (raw_iso or "").strip()
    if not cleaned:
        raise TicketIngestError(
            IngestFaultCode.MALFORMED_TIMESTAMP,
            "Timestamp string is empty",
            ticket_id=ticket_id,
        )
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise TicketIngestError(
            IngestFaultCode.MALFORMED_TIMESTAMP,
            f"Unparseable ISO-8601 timestamp '{raw_iso}'",
            ticket_id=ticket_id,
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise TicketIngestError(
            IngestFaultCode.MISSING_TIMEZONE,
            f"Timestamp '{raw_iso}' lacks explicit timezone offset (require Z or ±HH:MM)",
            ticket_id=ticket_id,
        )
    return parsed.astimezone(timezone.utc)


def floor_utc_bucket(utc_dt: datetime, *, bucket_minutes: int = 15) -> str:
    if bucket_minutes <= 0 or 60 % bucket_minutes != 0:
        raise ValueError(f"bucket_minutes must evenly divide 60, got {bucket_minutes}")
    utc_norm = utc_dt.astimezone(timezone.utc)
    floored_min = (utc_norm.minute // bucket_minutes) * bucket_minutes
    bucket_dt = utc_norm.replace(minute=floored_min, second=0, microsecond=0)
    return bucket_dt.strftime("%Y-%m-%dT%H:%MZ")


def _parse_money(raw_val: object, field_name: str, ticket_id: str) -> Decimal:
    try:
        dec = Decimal(str(raw_val).strip())
    except InvalidOperation as exc:
        raise TicketIngestError(
            IngestFaultCode.INVALID_PRICE,
            f"Field '{field_name}' is not a valid decimal price: '{raw_val}'",
            ticket_id=ticket_id,
        ) from exc
    if not dec.is_finite() or dec <= Decimal("0"):
        raise TicketIngestError(
            IngestFaultCode.INVALID_PRICE,
            f"Field '{field_name}' must be positive, got '{raw_val}'",
            ticket_id=ticket_id,
        )
    return dec.quantize(Decimal("0.01"))


def _validate_single_ticket(
    raw: Mapping[str, object],
    *,
    reference_utc: datetime,
    bucket_minutes: int,
    valid_tiers: frozenset[str],
    valid_floors: frozenset[str],
    seen_ids: set[str],
) -> SeatTicket:
    ticket_id = str(raw.get("ticket_id", "")).strip()
    if not ticket_id:
        raise TicketIngestError(IngestFaultCode.MISSING_TICKET_ID, "Missing ticket_id")
    if ticket_id in seen_ids:
        raise TicketIngestError(
            IngestFaultCode.DUPLICATE_TICKET_ID,
            f"Duplicate ticket_id '{ticket_id}' in showtime pool",
            ticket_id=ticket_id,
        )

    raw_curtain = str(raw.get("curtain_time", "")).strip()
    curtain_utc = parse_utc_timestamp(raw_curtain, ticket_id=ticket_id)
    delta_minutes = (curtain_utc - reference_utc).total_seconds() / 60.0
    if delta_minutes <= 0.0:
        raise TicketIngestError(
            IngestFaultCode.ALREADY_STARTED,
            f"Performance curtain {curtain_utc.isoformat()} already passed reference {reference_utc.isoformat()}",
            ticket_id=ticket_id,
        )

    tier = str(raw.get("tier", "")).strip()
    if tier not in valid_tiers:
        raise TicketIngestError(
            IngestFaultCode.UNKNOWN_TIER,
            f"Unrecognized seat tier '{tier}'",
            ticket_id=ticket_id,
        )

    floor = str(raw.get("floor", "")).strip()
    if floor not in valid_floors:
        raise TicketIngestError(
            IngestFaultCode.UNKNOWN_FLOOR,
            f"Unrecognized theater floor '{floor}'",
            ticket_id=ticket_id,
        )

    list_price = _parse_money(raw.get("list_price", ""), "list_price", ticket_id)
    benefit_price = _parse_money(raw.get("benefit_price", ""), "benefit_price", ticket_id)
    if benefit_price > list_price:
        raise TicketIngestError(
            IngestFaultCode.INVALID_PRICE,
            f"Benefit price {benefit_price} exceeds list price {list_price}",
            ticket_id=ticket_id,
        )

    remaining = int(raw.get("remaining_in_section", 0))
    if remaining <= 0:
        raise TicketIngestError(
            IngestFaultCode.INVALID_SEAT_COUNT,
            f"remaining_in_section must be positive, got {remaining}",
            ticket_id=ticket_id,
        )

    slot = max(1, int(raw.get("exposure_slot", 1)))
    raw_feats = raw.get("sightline_features") or ()
    features = tuple(float(x) for x in raw_feats) if isinstance(raw_feats, Sequence) else ()
    discount_ratio = float((list_price - benefit_price) / list_price)

    seen_ids.add(ticket_id)
    return SeatTicket(
        ticket_id=ticket_id,
        performance_id=str(raw.get("performance_id", "")).strip(),
        performance_title=str(raw.get("performance_title", "")).strip(),
        raw_curtain_time=raw_curtain,
        curtain_utc_iso=curtain_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        utc_bucket_key=floor_utc_bucket(curtain_utc, bucket_minutes=bucket_minutes),
        minutes_to_curtain=delta_minutes,
        tier=tier,
        floor=floor,
        seat_label=str(raw.get("seat_label", "")).strip(),
        list_price=list_price,
        benefit_price=benefit_price,
        discount_ratio=discount_ratio,
        remaining_in_section=remaining,
        exposure_slot=slot,
        sightline_features=features,
    )


def ingest_ticket_pool(
    raw_tickets: Sequence[Mapping[str, object]],
    *,
    reference_iso: str,
    bucket_minutes: int = 15,
    valid_tiers: frozenset[str] = DEFAULT_TIERS,
    valid_floors: frozenset[str] = DEFAULT_FLOORS,
) -> IngestBatchResult:
    reference_utc = parse_utc_timestamp(reference_iso, ticket_id="__reference__")
    accepted: list[SeatTicket] = []
    quarantined: list[QuarantinedTicket] = []
    bucket_counts: dict[str, int] = {}
    seen_ids: set[str] = set()

    for raw in raw_tickets:
        try:
            seat = _validate_single_ticket(
                raw,
                reference_utc=reference_utc,
                bucket_minutes=bucket_minutes,
                valid_tiers=valid_tiers,
                valid_floors=valid_floors,
                seen_ids=seen_ids,
            )
        except TicketIngestError as exc:
            quarantined.append(
                QuarantinedTicket(
                    ticket_id=exc.ticket_id or str(raw.get("ticket_id", "")),
                    fault_code=exc.fault_code,
                    detail=exc.detail,
                    raw_curtain_time=str(raw.get("curtain_time", "")),
                )
            )
            continue

        accepted.append(seat)
        bucket_counts[seat.utc_bucket_key] = bucket_counts.get(seat.utc_bucket_key, 0) + 1

    canonical_digest_body = {
        "reference_utc": reference_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accepted": [
            {
                "ticket_id": s.ticket_id,
                "curtain_utc": s.curtain_utc_iso,
                "bucket": s.utc_bucket_key,
                "tier": s.tier,
                "benefit_price": f"{s.benefit_price:.2f}",
            }
            for s in sorted(accepted, key=lambda item: item.ticket_id)
        ],
    }
    digest = hashlib.sha256(
        json.dumps(canonical_digest_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return IngestBatchResult(
        reference_utc_iso=reference_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        bucket_minutes=bucket_minutes,
        pool_digest=digest,
        accepted=tuple(accepted),
        quarantined=tuple(quarantined),
        bucket_counts=dict(sorted(bucket_counts.items())),
    )
