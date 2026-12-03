from __future__ import annotations

from typing import NamedTuple, Tuple


class UrgencyError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def serialize(self) -> dict[str, str]:
        return {"error_code": self.code, "message": self.message}


class UrgencyConfig(NamedTuple):
    half_life_minutes: float = 90.0
    softmax_temperature: float = 1.1
    scarcity_slope: float = 1.6
    urgency_scale: float = 4.5


class UrgencyScoreItem(NamedTuple):
    ticket_id: str
    utc_bucket_key: str
    minutes_to_curtain: float
    decay_factor: float
    scarcity_bonus: float
    raw_logit: float
    urgency_prob: float
    rank: int

    def as_record(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "utc_bucket_key": self.utc_bucket_key,
            "minutes_to_curtain": round(self.minutes_to_curtain, 3),
            "decay_factor": round(self.decay_factor, 6),
            "scarcity_bonus": round(self.scarcity_bonus, 6),
            "raw_logit": round(self.raw_logit, 6),
            "urgency_prob": round(self.urgency_prob, 6),
            "rank": self.rank,
        }


class UrgencyOutcome(NamedTuple):
    status: str
    log_partition: float
    items: Tuple[UrgencyScoreItem, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "status": self.status,
            "log_partition": round(self.log_partition, 6),
            "count": len(self.items),
            "items": [it.as_record() for it in self.items],
        }
