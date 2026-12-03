from __future__ import annotations

import json
import unittest
from pathlib import Path

from concert_seat_rerank.showtime_pool_ingest import (
    IngestFaultCode,
    TicketIngestError,
    floor_utc_bucket,
    ingest_ticket_pool,
    parse_utc_timestamp,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestShowtimePoolIngest(unittest.TestCase):
    def test_trap11_mixed_z_and_plus08_land_in_same_utc_bucket(self) -> None:
        """TRAP-11: Identical instants written as Z and +08:00 normalize to the same UTC countdown bucket."""
        dt_utc = parse_utc_timestamp("2026-12-03T11:30:00Z")
        dt_sh = parse_utc_timestamp("2026-12-03T19:30:00+08:00")
        self.assertEqual(dt_utc, dt_sh)
        self.assertEqual(floor_utc_bucket(dt_utc, bucket_minutes=15), floor_utc_bucket(dt_sh, bucket_minutes=15))

        res = ingest_ticket_pool(
            [
                {
                    "ticket_id": "T-Z",
                    "performance_id": "P1",
                    "performance_title": "音乐会",
                    "curtain_time": "2026-12-03T11:30:00Z",
                    "tier": "ORCHESTRA_A",
                    "floor": "F1_STALLS",
                    "seat_label": "1排1座",
                    "list_price": "400.00",
                    "benefit_price": "150.00",
                    "remaining_in_section": 2,
                    "exposure_slot": 1,
                    "sightline_features": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
                },
                {
                    "ticket_id": "T-BJ",
                    "performance_id": "P1",
                    "performance_title": "音乐会",
                    "curtain_time": "2026-12-03T19:30:00+08:00",
                    "tier": "MEZZANINE_B",
                    "floor": "F2_DRESS",
                    "seat_label": "2排1座",
                    "list_price": "380.00",
                    "benefit_price": "120.00",
                    "remaining_in_section": 2,
                    "exposure_slot": 2,
                    "sightline_features": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
                },
            ],
            reference_iso="2026-12-03T10:00:00Z",
        )
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.accepted[0].utc_bucket_key, res.accepted[1].utc_bucket_key)
        self.assertAlmostEqual(res.accepted[0].minutes_to_curtain, res.accepted[1].minutes_to_curtain, places=6)
        self.assertEqual(res.bucket_counts, {"2026-12-03T11:30Z": 2})

    def test_trap11_naive_timestamp_without_timezone_quarantined(self) -> None:
        """TRAP-11: Naive timestamps without Z or explicit offset are rejected into quarantine."""
        with self.assertRaises(TicketIngestError) as ctx:
            parse_utc_timestamp("2026-12-03T19:30:00", ticket_id="T-NAIVE")
        self.assertEqual(ctx.exception.fault_code, IngestFaultCode.MISSING_TIMEZONE)

    def test_sample_showtime_pool_isolates_dirty_timezone_record(self) -> None:
        doc = json.loads((DATA_DIR / "showtime_tickets.json").read_text(encoding="utf-8"))
        result = ingest_ticket_pool(doc["tickets"], reference_iso=doc["snapshot_utc"])
        self.assertEqual(len(result.accepted), 13)
        self.assertEqual(len(result.quarantined), 1)
        self.assertEqual(result.quarantined[0].ticket_id, "TKT-DIRTY-TZ")
        self.assertEqual(result.quarantined[0].fault_code, IngestFaultCode.MISSING_TIMEZONE)

    def test_past_curtain_and_invalid_pricing_quarantined(self) -> None:
        res = ingest_ticket_pool(
            [
                {
                    "ticket_id": "T-PAST",
                    "curtain_time": "2026-12-03T09:30:00Z",
                    "tier": "ORCHESTRA_A",
                    "floor": "F1_STALLS",
                    "list_price": "300.00",
                    "benefit_price": "100.00",
                    "remaining_in_section": 1,
                },
                {
                    "ticket_id": "T-OVERPRICE",
                    "curtain_time": "2026-12-03T11:30:00Z",
                    "tier": "ORCHESTRA_A",
                    "floor": "F1_STALLS",
                    "list_price": "200.00",
                    "benefit_price": "250.00",
                    "remaining_in_section": 1,
                },
            ],
            reference_iso="2026-12-03T10:00:00Z",
        )
        self.assertEqual(len(res.accepted), 0)
        codes = {q.ticket_id: q.fault_code for q in res.quarantined}
        self.assertEqual(codes["T-PAST"], IngestFaultCode.ALREADY_STARTED)
        self.assertEqual(codes["T-OVERPRICE"], IngestFaultCode.INVALID_PRICE)

    def test_duplicate_ticket_id_and_unknown_tier_quarantined(self) -> None:
        base_row = {
            "ticket_id": "T-DUP",
            "curtain_time": "2026-12-03T11:45:00Z",
            "tier": "BALCONY_C",
            "floor": "F3_GALLERY",
            "list_price": "220.00",
            "benefit_price": "60.00",
            "remaining_in_section": 3,
        }
        bad_tier = dict(base_row, ticket_id="T-BAD-TIER", tier="VIP_SKYBOX")
        res = ingest_ticket_pool([base_row, base_row, bad_tier], reference_iso="2026-12-03T10:00:00Z")
        self.assertEqual(len(res.accepted), 1)
        faults = {q.fault_code for q in res.quarantined}
        self.assertIn(IngestFaultCode.DUPLICATE_TICKET_ID, faults)
        self.assertIn(IngestFaultCode.UNKNOWN_TIER, faults)

    def test_pool_digest_is_deterministic_regardless_of_input_order(self) -> None:
        doc = json.loads((DATA_DIR / "showtime_tickets.json").read_text(encoding="utf-8"))
        forward = ingest_ticket_pool(doc["tickets"], reference_iso=doc["snapshot_utc"])
        reversed_res = ingest_ticket_pool(list(reversed(doc["tickets"])), reference_iso=doc["snapshot_utc"])
        self.assertEqual(forward.pool_digest, reversed_res.pool_digest)


if __name__ == "__main__":
    unittest.main()
