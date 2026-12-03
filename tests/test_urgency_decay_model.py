from __future__ import annotations

import json
import math
import unittest
from decimal import Decimal, getcontext
from pathlib import Path

from concert_seat_rerank.showtime_pool_ingest import ingest_ticket_pool
from concert_seat_rerank.urgency_decay_model import (
    UrgencyConfig,
    UrgencyError,
    bucket_urgency_summary,
    compute_seat_urgency_logit,
    safe_logsumexp,
    safe_softmax,
    score_pool_urgency,
    temperature_sensitivity_sweep,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestUrgencyDecayModel(unittest.TestCase):
    def test_trap31_extreme_positive_and_negative_logits_match_decimal_reference(self) -> None:
        """TRAP-31: Logits at +-500 avoid exp overflow/underflow and match Decimal reference <1e-6."""
        logits = [-500.0, 498.5, 500.0, 500.25]
        lse = safe_logsumexp(logits)
        probs, log_z = safe_softmax(logits, temperature=1.0)

        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, log_z, places=10)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertTrue(all(math.isfinite(p) for p in probs))

        getcontext().prec = 50
        anchor = Decimal("500.25")
        exps = [(Decimal(str(x)) - anchor).exp() for x in logits]
        denom = sum(exps)
        ref_lse = float(anchor + denom.ln())
        ref_probs = [float(e / denom) for e in exps]
        self.assertLess(abs(lse - ref_lse), 1e-6)
        for p_got, p_ref in zip(probs, ref_probs):
            self.assertLess(abs(p_got - p_ref), 1e-6)

    def test_trap31_deep_underflow_logits_stay_normalized(self) -> None:
        """TRAP-31: Deep negative logits (-750..-748) avoid 0/0 underflow and keep valid probability sum."""
        probs, log_z = safe_softmax([-750.0, -749.0, -748.0], temperature=1.0)
        self.assertTrue(math.isfinite(log_z))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[2], probs[1])
        self.assertGreater(probs[1], probs[0])

    def test_closer_curtain_and_scarcer_section_score_higher_urgency(self) -> None:
        _, _, logit_soon = compute_seat_urgency_logit(30.0, 1, 0.65)
        _, _, logit_later = compute_seat_urgency_logit(180.0, 6, 0.65)
        self.assertGreater(logit_soon, logit_later)

    def test_pool_urgency_ranks_earlier_curtain_performances_higher(self) -> None:
        doc = json.loads((DATA_DIR / "showtime_tickets.json").read_text(encoding="utf-8"))
        ingested = ingest_ticket_pool(doc["tickets"], reference_iso=doc["snapshot_utc"])
        outcome = score_pool_urgency(ingested.accepted, config=UrgencyConfig())
        self.assertEqual(outcome.status, "OK")
        self.assertAlmostEqual(sum(it.urgency_prob for it in outcome.items), 1.0, places=9)
        # 19:00+08:00 (60m to curtain) precedes 20:15+08:00 (135m to curtain)
        self.assertLess(outcome.items[0].minutes_to_curtain, outcome.items[-1].minutes_to_curtain)

    def test_empty_ticket_pool_returns_empty_status(self) -> None:
        out = score_pool_urgency(())
        self.assertEqual(out.status, "EMPTY_TICKETS")
        self.assertEqual(out.items, ())

    def test_invalid_logits_and_temperature_raise_urgency_error(self) -> None:
        with self.assertRaises(UrgencyError):
            safe_logsumexp([])
        with self.assertRaises(UrgencyError):
            safe_softmax([1.0, float("inf")], temperature=1.0)
        with self.assertRaises(UrgencyError):
            safe_softmax([1.0, 2.0], temperature=0.0)

    def test_bucket_urgency_summary_and_temperature_entropy_sweep(self) -> None:
        doc = json.loads((DATA_DIR / "showtime_tickets.json").read_text(encoding="utf-8"))
        ingested = ingest_ticket_pool(doc["tickets"], reference_iso=doc["snapshot_utc"])
        outcome = score_pool_urgency(ingested.accepted, config=UrgencyConfig())
        buckets = bucket_urgency_summary(outcome)
        self.assertIn("2026-12-03T11:30Z", buckets)
        total_mass = sum(float(v["urgency_mass"]) for v in buckets.values())
        self.assertAlmostEqual(total_mass, 1.0, places=4)

        sweep = temperature_sensitivity_sweep([-500.0, 499.0, 500.0], [0.5, 1.0, 2.0])
        self.assertEqual(len(sweep), 3)
        self.assertLess(sweep[0]["entropy"], sweep[2]["entropy"])


if __name__ == "__main__":
    unittest.main()
