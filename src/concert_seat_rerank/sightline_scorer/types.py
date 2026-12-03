from __future__ import annotations

from enum import Enum
from typing import NamedTuple, Tuple


class OodStatus(str, Enum):
    IN_DISTRIBUTION = "IN_DISTRIBUTION"
    OOD_REJECTED = "OOD_REJECTED"
    EMPTY_FEATURES = "EMPTY_FEATURES"


class SightlineScorerError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def serialize(self) -> dict[str, str]:
        return {"error_code": self.code, "message": self.message}


class SightlineConfig(NamedTuple):
    feature_weights: Tuple[float, ...] = (0.30, 0.24, 0.20, 0.14, 0.08, 0.04)
    in_dist_mean: Tuple[float, ...] = (0.87, 0.89, 0.84, 0.85, 0.82, 0.84)
    in_dist_std: Tuple[float, ...] = (0.06, 0.05, 0.06, 0.05, 0.05, 0.05)
    temperature: float = 1.85
    ood_zscore_threshold: float = 3.5
    pad_sentinel: float = -888.0


class AcousticProfile(NamedTuple):
    ticket_id: str
    features: Tuple[float, ...]
    valid_mask: Tuple[bool, ...] = ()

    def resolved_mask(self) -> Tuple[bool, ...]:
        if self.valid_mask:
            if len(self.valid_mask) != len(self.features):
                raise SightlineScorerError(
                    "MASK_MISMATCH",
                    f"valid_mask length {len(self.valid_mask)} != features length {len(self.features)}",
                )
            return self.valid_mask
        return tuple(True for _ in self.features)


class CalibrationSummary(NamedTuple):
    optimal_temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    sample_count: int

    def as_record(self) -> dict[str, object]:
        return {
            "optimal_temperature": round(self.optimal_temperature, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "sample_count": self.sample_count,
        }


class SightlineScore(NamedTuple):
    ticket_id: str
    valid_dims: int
    raw_quality_index: float
    pos_logit: float
    neg_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    ood_zscore: float
    free_energy: float
    ood_status: OodStatus

    @property
    def ood_rejected(self) -> bool:
        return self.ood_status != OodStatus.IN_DISTRIBUTION

    def as_record(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "valid_dims": self.valid_dims,
            "raw_quality_index": round(self.raw_quality_index, 6),
            "pos_logit": round(self.pos_logit, 6),
            "neg_logit": round(self.neg_logit, 6),
            "uncalibrated_prob": round(self.uncalibrated_prob, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "ood_zscore": round(self.ood_zscore, 6),
            "free_energy": round(self.free_energy, 6),
            "ood_status": self.ood_status.value,
            "ood_rejected": self.ood_rejected,
        }


class BatchSightlineResult(NamedTuple):
    batch_size: int
    padded_width: int
    scores: Tuple[SightlineScore, ...]

    def as_record(self) -> dict[str, object]:
        return {
            "batch_size": self.batch_size,
            "padded_width": self.padded_width,
            "scores": [s.as_record() for s in self.scores],
        }
