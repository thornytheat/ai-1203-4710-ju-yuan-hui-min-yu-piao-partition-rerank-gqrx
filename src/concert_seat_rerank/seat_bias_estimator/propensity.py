from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Mapping

from .types import (
    BiasModelSnapshot,
    BiasRegistryError,
    IpsAdjustment,
    StaleBiasVersionError,
)


def estimate_slot_propensity(
    exposure_slot: int,
    *,
    slot_propensities: Mapping[int, float] | None = None,
    decay_gamma: float = 0.72,
    min_propensity: float = 0.14,
) -> float:
    slot = max(1, int(exposure_slot))
    floor = max(0.05, min(1.0, float(min_propensity)))
    if slot_propensities and slot in slot_propensities:
        return max(floor, min(1.0, float(slot_propensities[slot])))
    parametric = 1.0 / (slot ** max(0.05, float(decay_gamma)))
    return max(floor, min(1.0, parametric))


class PropensityRegistry:
    def __init__(
        self,
        *,
        model_version: int = 1,
        decay_gamma: float = 0.72,
        min_propensity: float = 0.14,
        slot_propensities: Mapping[int, float] | None = None,
        updated_by: str = "system_init",
        updated_at: str | None = None,
    ) -> None:
        if model_version < 0:
            raise BiasRegistryError("INVALID_VERSION", f"model_version must be >= 0, got {model_version}")
        if not (0.05 <= min_propensity <= 1.0):
            raise BiasRegistryError("INVALID_FLOOR", f"min_propensity must be in [0.05, 1.0], got {min_propensity}")
        if decay_gamma <= 0.0:
            raise BiasRegistryError("INVALID_GAMMA", f"decay_gamma must be positive, got {decay_gamma}")

        self._version = int(model_version)
        self._decay_gamma = float(decay_gamma)
        self._min_propensity = float(min_propensity)
        self._slots: dict[int, float] = {}
        if slot_propensities:
            for k, v in slot_propensities.items():
                slot = int(k)
                val = float(v)
                if slot < 1 or not (0.0 < val <= 1.0):
                    raise BiasRegistryError("INVALID_SLOT_PROPENSITY", f"Invalid propensity {val} for slot {slot}")
                self._slots[slot] = val
        self._updated_by = updated_by
        self._updated_at = updated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._audit_trail: list[BiasModelSnapshot] = [self.snapshot()]

    @property
    def model_version(self) -> int:
        return self._version

    def _compute_digest(self) -> str:
        payload = {
            "model_version": self._version,
            "decay_gamma": round(self._decay_gamma, 6),
            "min_propensity": round(self._min_propensity, 6),
            "slot_propensities": {str(k): round(self._slots[k], 6) for k in sorted(self._slots)},
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def snapshot(self) -> BiasModelSnapshot:
        ordered = tuple((k, self._slots[k]) for k in sorted(self._slots))
        return BiasModelSnapshot(
            model_version=self._version,
            updated_by=self._updated_by,
            updated_at=self._updated_at,
            decay_gamma=self._decay_gamma,
            min_propensity=self._min_propensity,
            slot_propensities=ordered,
            model_digest=self._compute_digest(),
        )

    def history(self) -> tuple[BiasModelSnapshot, ...]:
        return tuple(self._audit_trail)

    def publish_revision(
        self,
        *,
        expected_version: int,
        slot_updates: Mapping[int, float] | None = None,
        decay_gamma: float | None = None,
        min_propensity: float | None = None,
        updated_by: str = "ops_analyst",
    ) -> BiasModelSnapshot:
        if expected_version != self._version:
            raise StaleBiasVersionError(
                expected_version=expected_version,
                active_version=self._version,
            )

        next_gamma = self._decay_gamma if decay_gamma is None else float(decay_gamma)
        next_floor = self._min_propensity if min_propensity is None else float(min_propensity)
        if next_gamma <= 0.0:
            raise BiasRegistryError("INVALID_GAMMA", f"decay_gamma must be positive, got {next_gamma}")
        if not (0.05 <= next_floor <= 1.0):
            raise BiasRegistryError("INVALID_FLOOR", f"min_propensity out of bounds: {next_floor}")

        staged_slots = dict(self._slots)
        if slot_updates:
            for key, raw_prob in slot_updates.items():
                slot = int(key)
                prob = float(raw_prob)
                if slot < 1 or not (0.0 < prob <= 1.0):
                    raise BiasRegistryError(
                        "INVALID_SLOT_PROPENSITY",
                        f"Slot {slot} propensity must be in (0, 1], got {prob}",
                    )
                staged_slots[slot] = prob

        self._slots = staged_slots
        self._decay_gamma = next_gamma
        self._min_propensity = next_floor
        self._version += 1
        self._updated_by = updated_by.strip() or "ops_analyst"
        self._updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snap = self.snapshot()
        self._audit_trail.append(snap)
        return snap

    def compute_ips(self, exposure_slot: int, *, damping: float = 0.42) -> IpsAdjustment:
        prop = estimate_slot_propensity(
            exposure_slot,
            slot_propensities=self._slots,
            decay_gamma=self._decay_gamma,
            min_propensity=self._min_propensity,
        )
        inv = 1.0 / prop
        damped = 1.0 + max(0.0, float(damping)) * math.log1p(inv - 1.0)
        return IpsAdjustment(
            exposure_slot=max(1, int(exposure_slot)),
            propensity=prop,
            inverse_weight=inv,
            damped_multiplier=damped,
            model_version=self._version,
        )
