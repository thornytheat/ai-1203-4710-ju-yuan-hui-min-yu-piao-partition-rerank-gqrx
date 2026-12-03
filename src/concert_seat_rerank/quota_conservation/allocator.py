from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP
from typing import Mapping

from .types import (
    BudgetAllocationPlan,
    BudgetShare,
    IntegerQuotaPlan,
    IntegerShare,
    QuotaAllocationError,
)


def _to_non_negative_decimal(raw: object, label: str) -> Decimal:
    try:
        dec = Decimal(str(raw).strip())
    except InvalidOperation as exc:
        raise QuotaAllocationError("INVALID_DECIMAL", f"Cannot parse {label}: '{raw}'") from exc
    if not dec.is_finite() or dec < Decimal("0"):
        raise QuotaAllocationError("NEGATIVE_OR_NONFINITE", f"{label} must be finite non-negative, got '{raw}'")
    return dec


def _parse_weights(weights: Mapping[str, object]) -> list[tuple[str, Decimal]]:
    if not weights:
        raise QuotaAllocationError("EMPTY_WEIGHTS", "Weight mapping cannot be empty")
    parsed: list[tuple[str, Decimal]] = []
    total_w = Decimal("0")
    for key in sorted(weights.keys()):
        w = _to_non_negative_decimal(weights[key], f"weight[{key}]")
        parsed.append((str(key), w))
        total_w += w
    if total_w <= Decimal("0"):
        raise QuotaAllocationError("ZERO_TOTAL_WEIGHT", "Sum of allocation weights must be strictly positive")
    return parsed


def assert_conservation(expected_total: Decimal | int, allocated_values: tuple[Decimal, ...] | tuple[int, ...]) -> None:
    if isinstance(expected_total, int):
        actual_int = sum(int(v) for v in allocated_values)
        if actual_int != expected_total:
            raise QuotaAllocationError(
                "CONSERVATION_VIOLATION",
                f"Integer quota conservation violated: sum={actual_int} != expected={expected_total}",
            )
        return

    actual_dec = sum((Decimal(v) for v in allocated_values), Decimal("0"))
    if actual_dec != expected_total:
        raise QuotaAllocationError(
            "CONSERVATION_VIOLATION",
            f"Budget conservation violated: sum={actual_dec} != expected={expected_total}",
        )


def allocate_decimal_budget(
    total_budget: str | Decimal | int,
    weights: Mapping[str, object],
    *,
    campaign_id: str = "SUBSIDY-DEFAULT",
    currency: str = "CNY",
    precision: str | Decimal = Decimal("0.01"),
) -> BudgetAllocationPlan:
    step = _to_non_negative_decimal(precision, "precision")
    if step <= Decimal("0"):
        raise QuotaAllocationError("INVALID_PRECISION", "precision must be strictly positive")

    raw_budget = _to_non_negative_decimal(total_budget, "total_budget")
    total_units_dec = raw_budget / step
    if total_units_dec != total_units_dec.to_integral_value(rounding=ROUND_DOWN):
        raise QuotaAllocationError(
            "UNALIGNED_BUDGET",
            f"total_budget {raw_budget} is not an exact multiple of precision {step}",
        )
    total_units = int(total_units_dec)

    parsed_weights = _parse_weights(weights)
    weight_sum = sum((w for _, w in parsed_weights), Decimal("0"))

    provisional: list[tuple[str, Decimal, Decimal, int, Decimal]] = []
    allocated_units = 0
    for key, w in parsed_weights:
        exact_units = (Decimal(total_units) * w) / weight_sum
        base_units = int(exact_units.to_integral_value(rounding=ROUND_DOWN))
        rem_units = exact_units - Decimal(base_units)
        provisional.append((key, w, exact_units * step, base_units, rem_units))
        allocated_units += base_units

    leftover = total_units - allocated_units
    # Largest Remainder (Hamilton) ordering: highest remainder first, then highest weight, then key
    priority_indices = sorted(
        range(len(provisional)),
        key=lambda idx: (-provisional[idx][4], -provisional[idx][1], provisional[idx][0]),
    )
    bonus_set = set(priority_indices[:leftover])

    shares: list[BudgetShare] = []
    for idx, (key, w, exact_amt, base_u, rem_u) in enumerate(provisional):
        got_bonus = idx in bonus_set
        final_units = base_u + (1 if got_bonus else 0)
        final_amt = (Decimal(final_units) * step).quantize(step)
        shares.append(
            BudgetShare(
                bucket_key=key,
                weight=w,
                exact_quota=exact_amt,
                allocated_amount=final_amt,
                remainder_units=rem_u,
                received_extra_unit=got_bonus,
            )
        )

    assert_conservation(raw_budget.quantize(step), tuple(s.allocated_amount for s in shares))
    allocated_total = sum((s.allocated_amount for s in shares), Decimal("0")).quantize(step)
    return BudgetAllocationPlan(
        campaign_id=campaign_id,
        currency=currency,
        precision=step,
        total_budget=raw_budget.quantize(step),
        allocated_total=allocated_total,
        conserved=allocated_total == raw_budget.quantize(step),
        shares=tuple(shares),
    )


def allocate_integer_quota(
    total_seats: int,
    weights: Mapping[str, object],
    *,
    campaign_id: str = "QUOTA-DEFAULT",
) -> IntegerQuotaPlan:
    if total_seats < 0:
        raise QuotaAllocationError("NEGATIVE_SEATS", f"total_seats must be non-negative, got {total_seats}")
    parsed_weights = _parse_weights(weights)
    weight_sum = sum((w for _, w in parsed_weights), Decimal("0"))

    provisional: list[tuple[str, Decimal, Decimal, int, Decimal]] = []
    floor_sum = 0
    for key, w in parsed_weights:
        exact_q = (Decimal(total_seats) * w) / weight_sum
        base_q = int(exact_q.to_integral_value(rounding=ROUND_DOWN))
        rem_q = exact_q - Decimal(base_q)
        provisional.append((key, w, exact_q, base_q, rem_q))
        floor_sum += base_q

    leftover = total_seats - floor_sum
    order = sorted(
        range(len(provisional)),
        key=lambda idx: (-provisional[idx][4], -provisional[idx][1], provisional[idx][0]),
    )
    bonus = set(order[:leftover])

    shares: list[IntegerShare] = []
    for idx, (key, w, exact_q, base_q, rem_q) in enumerate(provisional):
        got_extra = idx in bonus
        shares.append(
            IntegerShare(
                bucket_key=key,
                weight=w,
                exact_quota=exact_q,
                allocated_seats=base_q + (1 if got_extra else 0),
                remainder=rem_q,
                received_extra_seat=got_extra,
            )
        )

    assert_conservation(total_seats, tuple(s.allocated_seats for s in shares))
    return IntegerQuotaPlan(
        campaign_id=campaign_id,
        total_seats=total_seats,
        allocated_total=sum(s.allocated_seats for s in shares),
        conserved=True,
        shares=tuple(shares),
    )


def naive_rounded_budget_drift(
    total_budget: str | Decimal,
    weights: Mapping[str, object],
    *,
    precision: Decimal = Decimal("0.01"),
) -> Decimal:
    budget = _to_non_negative_decimal(total_budget, "total_budget").quantize(precision)
    parsed = _parse_weights(weights)
    w_sum = sum((w for _, w in parsed), Decimal("0"))
    naive_sum = sum(
        ((budget * w / w_sum).quantize(precision, rounding=ROUND_HALF_UP) for _, w in parsed),
        Decimal("0"),
    ).quantize(precision)
    return naive_sum - budget
