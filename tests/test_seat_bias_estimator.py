from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from concert_seat_rerank.seat_bias_estimator import (
    BiasRegistryError,
    PropensityRegistry,
    StaleBiasVersionError,
    estimate_slot_propensity,
)
from concert_seat_rerank.venue_store import VenueStateStore

DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestSeatBiasEstimator(unittest.TestCase):
    def test_trap26_optimistic_lock_rejects_stale_propensity_publish(self) -> None:
        """TRAP-26: Stale version submission is rejected without overwriting newer propensity curve."""
        registry = PropensityRegistry(model_version=5, slot_propensities={1: 1.0, 2: 0.64, 8: 0.20})
        snap_v6 = registry.publish_revision(
            expected_version=5,
            slot_updates={8: 0.18},
            updated_by="ops_lead",
        )
        self.assertEqual(snap_v6.model_version, 6)

        with self.assertRaises(StaleBiasVersionError) as ctx:
            registry.publish_revision(
                expected_version=5,
                slot_updates={8: 0.50},
                updated_by="stale_client",
            )
        self.assertEqual(ctx.exception.code, "BIAS_VERSION_CONFLICT")
        self.assertEqual(ctx.exception.expected_version, 5)
        self.assertEqual(ctx.exception.active_version, 6)
        self.assertAlmostEqual(dict(registry.snapshot().slot_propensities)[8], 0.18, places=6)

    def test_trap26_sqlite_venue_store_optimistic_lock_conflict(self) -> None:
        """TRAP-26: SQLite WAL propensity store rejects stale version writes atomically."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VenueStateStore(Path(tmpdir) / "venue.db")
            store.load_seed_files(
                tickets_path=DATA_DIR / "showtime_tickets.json",
                propensity_path=DATA_DIR / "propensity_model.json",
                subsidy_path=DATA_DIR / "subsidy_campaigns.json",
                calibration_path=DATA_DIR / "calibration_holdout.json",
            )
            snap6 = store.commit_propensity_revision(
                expected_version=5,
                slot_updates={9: 0.16},
                updated_by="shift_a",
            )
            self.assertEqual(snap6.model_version, 6)

            with self.assertRaises(StaleBiasVersionError):
                store.commit_propensity_revision(
                    expected_version=5,
                    slot_updates={9: 0.45},
                    updated_by="shift_b_stale",
                )
            reloaded = store.fetch_propensity_registry()
            self.assertEqual(reloaded.model_version, 6)
            self.assertAlmostEqual(dict(reloaded.snapshot().slot_propensities)[9], 0.16, places=6)

    def test_ips_multiplier_grows_monotonically_for_deeper_slots(self) -> None:
        reg = PropensityRegistry(model_version=1, slot_propensities={1: 1.0, 4: 0.38, 9: 0.17})
        ips1 = reg.compute_ips(1)
        ips4 = reg.compute_ips(4)
        ips9 = reg.compute_ips(9)
        self.assertAlmostEqual(ips1.damped_multiplier, 1.0, places=9)
        self.assertGreater(ips4.damped_multiplier, ips1.damped_multiplier)
        self.assertGreater(ips9.damped_multiplier, ips4.damped_multiplier)

    def test_parametric_fallback_respects_min_propensity_floor(self) -> None:
        prop_deep = estimate_slot_propensity(50, decay_gamma=0.85, min_propensity=0.14)
        self.assertAlmostEqual(prop_deep, 0.14, places=9)

    def test_invalid_slot_propensity_and_gamma_rejected(self) -> None:
        reg = PropensityRegistry(model_version=2)
        with self.assertRaises(BiasRegistryError):
            reg.publish_revision(expected_version=2, slot_updates={1: 1.5})
        with self.assertRaises(BiasRegistryError):
            reg.publish_revision(expected_version=2, decay_gamma=-0.3)

    def test_digest_and_audit_history_track_every_revision(self) -> None:
        reg = PropensityRegistry(model_version=1, slot_propensities={1: 1.0, 2: 0.65})
        d1 = reg.snapshot().model_digest
        snap2 = reg.publish_revision(expected_version=1, slot_updates={2: 0.60})
        self.assertNotEqual(d1, snap2.model_digest)
        self.assertEqual(len(reg.history()), 2)


if __name__ == "__main__":
    unittest.main()
