from __future__ import annotations

import math
from typing import Sequence

from concert_seat_rerank.showtime_pool_ingest import SeatTicket

from .types import (
    UrgencyConfig,
    UrgencyError,
    UrgencyOutcome,
    UrgencyScoreItem,
)


def _ensure_finite_vector(values: Sequence[float]) -> None:
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise UrgencyError("NON_FINITE_LOGIT", f"Logit at position {idx} is not finite: {val}")


def safe_logsumexp(logits: Sequence[float]) -> float:
    if not logits:
        raise UrgencyError("EMPTY_LOGITS", "safe_logsumexp requires at least one logit")
    _ensure_finite_vector(logits)
    peak = max(logits)
    shifted_sum = math.fsum(math.exp(x - peak) for x in logits)
    return peak + math.log(shifted_sum)


def safe_softmax(logits: Sequence[float], *, temperature: float = 1.0) -> tuple[tuple[float, ...], float]:
    if not logits:
        raise UrgencyError("EMPTY_LOGITS", "safe_softmax requires at least one logit")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise UrgencyError("INVALID_TEMPERATURE", f"temperature must be positive finite, got {temperature}")
    _ensure_finite_vector(logits)

    scaled = [float(x) / temperature for x in logits]
    log_z = safe_logsumexp(scaled)
    probs = tuple(math.exp(x - log_z) for x in scaled)
    return probs, log_z


def compute_seat_urgency_logit(
    minutes_to_curtain: float,
    remaining_in_section: int,
    discount_ratio: float,
    *,
    config: UrgencyConfig = UrgencyConfig(),
) -> tuple[float, float, float]:
    if not math.isfinite(minutes_to_curtain) or minutes_to_curtain < 0.0:
        raise UrgencyError(
            "INVALID_COUNTDOWN",
            f"minutes_to_curtain must be non-negative finite, got {minutes_to_curtain}",
        )
    half_life = max(1.0, float(config.half_life_minutes))
    decay = math.exp(-math.log(2.0) * (minutes_to_curtain / half_life))
    scarcity = float(config.scarcity_slope) / math.sqrt(max(1, int(remaining_in_section)))
    discount_clamped = max(0.0, min(1.0, float(discount_ratio)))
    raw_logit = float(config.urgency_scale) * decay + scarcity + 0.85 * discount_clamped
    return decay, scarcity, raw_logit


def score_pool_urgency(
    tickets: Sequence[SeatTicket],
    *,
    config: UrgencyConfig = UrgencyConfig(),
) -> UrgencyOutcome:
    if not tickets:
        return UrgencyOutcome(status="EMPTY_TICKETS", log_partition=0.0, items=())

    intermediate: list[tuple[SeatTicket, float, float, float]] = []
    logits: list[float] = []
    for seat in tickets:
        decay, scarcity, logit = compute_seat_urgency_logit(
            seat.minutes_to_curtain,
            seat.remaining_in_section,
            seat.discount_ratio,
            config=config,
        )
        intermediate.append((seat, decay, scarcity, logit))
        logits.append(logit)

    probs, log_z = safe_softmax(logits, temperature=config.softmax_temperature)
    paired = [
        (intermediate[i][0], intermediate[i][1], intermediate[i][2], intermediate[i][3], probs[i])
        for i in range(len(intermediate))
    ]
    paired.sort(key=lambda row: (-row[4], row[0].minutes_to_curtain, row[0].ticket_id))

    scored = tuple(
        UrgencyScoreItem(
            ticket_id=row[0].ticket_id,
            utc_bucket_key=row[0].utc_bucket_key,
            minutes_to_curtain=row[0].minutes_to_curtain,
            decay_factor=row[1],
            scarcity_bonus=row[2],
            raw_logit=row[3],
            urgency_prob=row[4],
            rank=rank_idx,
        )
        for rank_idx, row in enumerate(paired, start=1)
    )
    return UrgencyOutcome(status="OK", log_partition=log_z, items=scored)


def bucket_urgency_summary(outcome: UrgencyOutcome) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[UrgencyScoreItem]] = {}
    for item in outcome.items:
        grouped.setdefault(item.utc_bucket_key, []).append(item)

    summary: dict[str, dict[str, object]] = {}
    for bucket_key in sorted(grouped):
        members = grouped[bucket_key]
        prob_mass = math.fsum(m.urgency_prob for m in members)
        peak_member = max(members, key=lambda m: (m.urgency_prob, -m.minutes_to_curtain))
        avg_minutes = math.fsum(m.minutes_to_curtain for m in members) / len(members)
        summary[bucket_key] = {
            "seat_count": len(members),
            "urgency_mass": round(prob_mass, 6),
            "avg_minutes_to_curtain": round(avg_minutes, 3),
            "top_ticket_id": peak_member.ticket_id,
        }
    return summary


def temperature_sensitivity_sweep(
    logits: Sequence[float],
    temperatures: Sequence[float],
) -> list[dict[str, float]]:
    report: list[dict[str, float]] = []
    for temp in temperatures:
        probs, log_z = safe_softmax(logits, temperature=temp)
        entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
        report.append(
            {
                "temperature": float(temp),
                "log_partition": round(log_z, 6),
                "max_prob": round(max(probs), 6),
                "entropy": round(entropy, 6),
            }
        )
    return report
