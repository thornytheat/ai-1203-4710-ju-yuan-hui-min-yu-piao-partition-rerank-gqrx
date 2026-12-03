from __future__ import annotations

import unittest
from decimal import Decimal

from concert_seat_rerank.quota_conservation import (
    QuotaAllocationError,
    allocate_decimal_budget,
    allocate_integer_quota,
    assert_conservation,
    naive_rounded_budget_drift,
)


class TestQuotaConservation(unittest.TestCase):
    def test_trap24_decimal_subsidy_split_conserves_exact_total_for_thirds(self) -> None:
        """TRAP-24: Splitting 100.00 across 3 equal tiers via Hamilton method conserves exact 100.00."""
        weights = {"ORCHESTRA_A": "1", "MEZZANINE_B": "1", "BALCONY_C": "1"}
        plan = allocate_decimal_budget("100.00", weights, campaign_id="CAMP-3WAY")
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocated_total, Decimal("100.00"))
        amounts = sorted(s.allocated_amount for s in plan.shares)
        self.assertEqual(amounts, [Decimal("33.33"), Decimal("33.33"), Decimal("33.34")])
        # Verify naive rounding suffers -0.01 drift
        self.assertEqual(naive_rounded_budget_drift("100.00", weights), Decimal("-0.01"))

    def test_trap24_decimal_subsidy_conserves_when_naive_rounds_up_over_budget(self) -> None:
        """TRAP-24: Splitting 100.00 across 6 equal tiers avoids +0.02 naive overshoot."""
        weights = {f"TIER-{i}": "1" for i in range(6)}
        plan = allocate_decimal_budget("100.00", weights)
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocated_total, Decimal("100.00"))
        self.assertEqual(naive_rounded_budget_drift("100.00", weights), Decimal("0.02"))

    def test_trap24_integer_ticket_quota_largest_remainder_exact_sum(self) -> None:
        """TRAP-24: Allocating 10 seats across 7 equal weights assigns exact 10 seats total."""
        weights = {f"SEC-{i}": "1" for i in range(7)}
        plan = allocate_integer_quota(10, weights, campaign_id="SEAT-7WAY")
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocated_total, 10)
        seat_counts = sorted(s.allocated_seats for s in plan.shares)
        self.assertEqual(seat_counts, [1, 1, 1, 1, 2, 2, 2])

    def test_largest_remainder_awards_extra_unit_to_highest_fraction_first(self) -> None:
        # Total 10 across weights 1:1:8 -> exact 1.0, 1.0, 8.0; test 11 across 2:3:5 -> 2.2, 3.3, 5.5
        plan = allocate_integer_quota(11, {"A": "2", "B": "3", "C": "5"})
        by_key = {s.bucket_key: s for s in plan.shares}
        self.assertEqual(by_key["C"].allocated_seats, 6)
        self.assertTrue(by_key["C"].received_extra_seat)
        self.assertEqual(by_key["A"].allocated_seats, 2)
        self.assertEqual(by_key["B"].allocated_seats, 3)

    def test_conservation_assertion_raises_on_tampered_sum(self) -> None:
        with self.assertRaises(QuotaAllocationError) as ctx:
            assert_conservation(Decimal("100.00"), (Decimal("33.33"), Decimal("33.33"), Decimal("33.33")))
        self.assertEqual(ctx.exception.code, "CONSERVATION_VIOLATION")

    def test_invalid_weights_and_unaligned_budget_rejected(self) -> None:
        with self.assertRaises(QuotaAllocationError):
            allocate_decimal_budget("100.005", {"A": "1"}, precision="0.01")
        with self.assertRaises(QuotaAllocationError):
            allocate_integer_quota(5, {"A": "0", "B": "0"})


if __name__ == "__main__":
    unittest.main()
