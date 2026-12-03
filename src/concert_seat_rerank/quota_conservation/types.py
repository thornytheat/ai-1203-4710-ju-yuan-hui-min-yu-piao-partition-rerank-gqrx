from __future__ import annotations

from decimal import Decimal
from typing import NamedTuple, Tuple


class QuotaAllocationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def serialize(self) -> dict[str, str]:
        return {"error_code": self.code, "message": self.message}


class BudgetShare(NamedTuple):
    bucket_key: str
    weight: Decimal
    exact_quota: Decimal
    allocated_amount: Decimal
    remainder_units: Decimal
    received_extra_unit: bool

    def as_record(self) -> dict[str, object]:
        return {
            "bucket_key": self.bucket_key,
            "weight": str(self.weight),
            "exact_quota": f"{self.exact_quota:.6f}",
            "allocated_amount": f"{self.allocated_amount:.2f}",
            "remainder_units": f"{self.remainder_units:.6f}",
            "received_extra_unit": self.received_extra_unit,
        }


class BudgetAllocationPlan(NamedTuple):
    campaign_id: str
    currency: str
    precision: Decimal
    total_budget: Decimal
    allocated_total: Decimal
    conserved: bool
    shares: Tuple[BudgetShare, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "campaign_id": self.campaign_id,
            "currency": self.currency,
            "precision": str(self.precision),
            "total_budget": f"{self.total_budget:.2f}",
            "allocated_total": f"{self.allocated_total:.2f}",
            "conserved": self.conserved,
            "shares": [s.as_record() for s in self.shares],
        }


class IntegerShare(NamedTuple):
    bucket_key: str
    weight: Decimal
    exact_quota: Decimal
    allocated_seats: int
    remainder: Decimal
    received_extra_seat: bool

    def as_record(self) -> dict[str, object]:
        return {
            "bucket_key": self.bucket_key,
            "weight": str(self.weight),
            "exact_quota": f"{self.exact_quota:.6f}",
            "allocated_seats": self.allocated_seats,
            "remainder": f"{self.remainder:.6f}",
            "received_extra_seat": self.received_extra_seat,
        }


class IntegerQuotaPlan(NamedTuple):
    campaign_id: str
    total_seats: int
    allocated_total: int
    conserved: bool
    shares: Tuple[IntegerShare, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "campaign_id": self.campaign_id,
            "total_seats": self.total_seats,
            "allocated_total": self.allocated_total,
            "conserved": self.conserved,
            "shares": [s.as_record() for s in self.shares],
        }
