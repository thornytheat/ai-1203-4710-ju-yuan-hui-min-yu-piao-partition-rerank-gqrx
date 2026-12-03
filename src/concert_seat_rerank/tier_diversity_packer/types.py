from __future__ import annotations

from enum import Enum
from typing import Mapping, NamedTuple, Tuple

from concert_seat_rerank.showtime_pool_ingest import SeatTicket


class PackStatus(str, Enum):
    OK = "OK"
    EMPTY_POOL = "EMPTY_POOL"
    ALL_OOD_REJECTED = "ALL_OOD_REJECTED"


class PackerConfig(NamedTuple):
    rrf_k: int = 25
    quantile_alpha: float = 0.40
    urgency_weight: float = 0.36
    sightline_weight: float = 0.42
    value_weight: float = 0.22
    max_per_tier: int = 2
    max_per_floor: int = 3
    enable_ips_debiasing: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "rrf_k": self.rrf_k,
            "quantile_alpha": round(self.quantile_alpha, 6),
            "urgency_weight": round(self.urgency_weight, 6),
            "sightline_weight": round(self.sightline_weight, 6),
            "value_weight": round(self.value_weight, 6),
            "max_per_tier": self.max_per_tier,
            "max_per_floor": self.max_per_floor,
            "enable_ips_debiasing": self.enable_ips_debiasing,
        }


class ChannelBreakdown(NamedTuple):
    channel: str
    raw_value: float
    channel_rank: int
    rrf_component: float
    quantile_component: float
    calibrated_value: float

    def as_record(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "raw_value": round(self.raw_value, 6),
            "channel_rank": self.channel_rank,
            "rrf_component": round(self.rrf_component, 6),
            "quantile_component": round(self.quantile_component, 6),
            "calibrated_value": round(self.calibrated_value, 6),
        }


class PackedSeatItem(NamedTuple):
    rank: int
    ticket_id: str
    performance_id: str
    seat_label: str
    tier: str
    floor: str
    utc_bucket_key: str
    minutes_to_curtain: float
    benefit_price: str
    exposure_slot: int
    ips_multiplier: float
    fused_base_score: float
    final_score: float
    channels: Tuple[ChannelBreakdown, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "ticket_id": self.ticket_id,
            "performance_id": self.performance_id,
            "seat_label": self.seat_label,
            "tier": self.tier,
            "floor": self.floor,
            "utc_bucket_key": self.utc_bucket_key,
            "minutes_to_curtain": round(self.minutes_to_curtain, 3),
            "benefit_price": self.benefit_price,
            "exposure_slot": self.exposure_slot,
            "ips_multiplier": round(self.ips_multiplier, 6),
            "fused_base_score": round(self.fused_base_score, 6),
            "final_score": round(self.final_score, 6),
            "channels": [ch.as_record() for ch in self.channels],
        }


class ScoredSeat(NamedTuple):
    seat: SeatTicket
    final_score: float
    fused_base_score: float
    ips_multiplier: float
    channels: Tuple[ChannelBreakdown, ...]

    def as_snapshot_entry(self, *, rank: int) -> dict[str, object]:
        record = PackedSeatItem(
            rank=rank,
            ticket_id=self.seat.ticket_id,
            performance_id=self.seat.performance_id,
            seat_label=self.seat.seat_label,
            tier=self.seat.tier,
            floor=self.seat.floor,
            utc_bucket_key=self.seat.utc_bucket_key,
            minutes_to_curtain=self.seat.minutes_to_curtain,
            benefit_price=f"{self.seat.benefit_price:.2f}",
            exposure_slot=self.seat.exposure_slot,
            ips_multiplier=self.ips_multiplier,
            fused_base_score=self.fused_base_score,
            final_score=self.final_score,
            channels=self.channels,
        ).as_record()
        record["performance_status"] = self.seat.performance_status
        record["ticket_origin"] = self.seat.ticket_origin
        return record


class RerankOutcome(NamedTuple):
    status: PackStatus
    policy_digest: str
    bias_model_version: int
    ood_rejected_ids: Tuple[str, ...]
    deferred_by_diversity_ids: Tuple[str, ...]
    tier_distribution: Mapping[str, int]
    floor_distribution: Mapping[str, int]
    ranked_seats: Tuple[PackedSeatItem, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "policy_digest": self.policy_digest,
            "bias_model_version": self.bias_model_version,
            "selected_count": len(self.ranked_seats),
            "ood_rejected_ids": list(self.ood_rejected_ids),
            "deferred_by_diversity_ids": list(self.deferred_by_diversity_ids),
            "tier_distribution": dict(self.tier_distribution),
            "floor_distribution": dict(self.floor_distribution),
            "ranked_seats": [seat.as_record() for seat in self.ranked_seats],
        }


class RerankEvalReport(NamedTuple):
    session_count: int
    empty_positive_sessions: int
    empty_prediction_sessions: int
    all_negative_bucket: bool
    metric_status: str
    macro_f1: float
    micro_f1: float
    mean_ndcg: float
    pr_auc: float

    def as_record(self) -> dict[str, object]:
        return {
            "session_count": self.session_count,
            "empty_positive_sessions": self.empty_positive_sessions,
            "empty_prediction_sessions": self.empty_prediction_sessions,
            "all_negative_bucket": self.all_negative_bucket,
            "metric_status": self.metric_status,
            "macro_f1": round(self.macro_f1, 6),
            "micro_f1": round(self.micro_f1, 6),
            "mean_ndcg": round(self.mean_ndcg, 6),
            "pr_auc": round(self.pr_auc, 6),
        }
