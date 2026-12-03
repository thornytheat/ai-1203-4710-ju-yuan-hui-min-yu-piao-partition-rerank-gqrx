from __future__ import annotations

from typing import Mapping, NamedTuple, Tuple


class BiasRegistryError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def serialize(self) -> dict[str, object]:
        return {"error_code": self.code, "message": self.message}


class StaleBiasVersionError(BiasRegistryError):
    def __init__(self, expected_version: int, active_version: int) -> None:
        super().__init__(
            "BIAS_VERSION_CONFLICT",
            f"Propensity update rejected: expected version {expected_version}, active version is {active_version}",
        )
        self.expected_version = expected_version
        self.active_version = active_version

    def serialize(self) -> dict[str, object]:
        return {
            "error_code": self.code,
            "message": self.message,
            "expected_version": self.expected_version,
            "active_version": self.active_version,
        }


class BiasModelSnapshot(NamedTuple):
    model_version: int
    updated_by: str
    updated_at: str
    decay_gamma: float
    min_propensity: float
    slot_propensities: Tuple[Tuple[int, float], ...]
    model_digest: str

    def as_record(self) -> dict[str, object]:
        return {
            "model_version": self.model_version,
            "updated_by": self.updated_by,
            "updated_at": self.updated_at,
            "decay_gamma": round(self.decay_gamma, 6),
            "min_propensity": round(self.min_propensity, 6),
            "slot_propensities": {str(k): round(v, 6) for k, v in self.slot_propensities},
            "model_digest": self.model_digest,
        }

    @classmethod
    def slot_map_from_mapping(cls, raw_slots: Mapping[str, object]) -> dict[int, float]:
        resolved: dict[int, float] = {}
        for key, val in raw_slots.items():
            slot_idx = int(key)
            prob = float(val)
            if slot_idx < 1 or not (0.0 < prob <= 1.0):
                raise BiasRegistryError(
                    "INVALID_SLOT_PROPENSITY",
                    f"Slot {slot_idx} propensity must be in (0, 1], got {prob}",
                )
            resolved[slot_idx] = prob
        return resolved


class IpsAdjustment(NamedTuple):
    exposure_slot: int
    propensity: float
    inverse_weight: float
    damped_multiplier: float
    model_version: int

    def as_record(self) -> dict[str, object]:
        return {
            "exposure_slot": self.exposure_slot,
            "propensity": round(self.propensity, 6),
            "inverse_weight": round(self.inverse_weight, 6),
            "damped_multiplier": round(self.damped_multiplier, 6),
            "model_version": self.model_version,
        }
