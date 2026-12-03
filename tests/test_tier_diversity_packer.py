from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path

from concert_seat_rerank.seat_bias_estimator import PropensityRegistry
from concert_seat_rerank.showtime_pool_ingest import SeatTicket, ingest_ticket_pool
from concert_seat_rerank.sightline_scorer import OodStatus, SightlineAcousticScorer, SightlineScore
from concert_seat_rerank.tier_diversity_packer import (
    PackStatus,
    PackerConfig,
    TierDiversityPacker,
    evaluate_rerank_metrics,
    naive_uncalibrated_sum_order,
)
from concert_seat_rerank.urgency_decay_model import UrgencyScoreItem, score_pool_urgency

DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestTierDiversityPacker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        doc = json.loads((DATA_DIR / "showtime_tickets.json").read_text(encoding="utf-8"))
        cls.ingested = ingest_ticket_pool(doc["tickets"], reference_iso=doc["snapshot_utc"])
        cls.urgency = score_pool_urgency(cls.ingested.accepted)
        cls.sight = SightlineAcousticScorer().score_tickets(cls.ingested.accepted)
        prop_doc = json.loads((DATA_DIR / "propensity_model.json").read_text(encoding="utf-8"))
        slots = {int(k): float(v) for k, v in prop_doc["slot_propensities"].items()}
        cls.registry = PropensityRegistry(model_version=prop_doc["model_version"], slot_propensities=slots)

    def test_trap50_channel_scale_invariance_under_500x_multiplier(self) -> None:
        """TRAP-50: Scaling urgency raw scores by 500x leaves RRF+quantile rerank order unchanged."""
        scaled_urgency = [
            UrgencyScoreItem(
                u.ticket_id,
                u.utc_bucket_key,
                u.minutes_to_curtain,
                u.decay_factor,
                u.scarcity_bonus,
                u.raw_logit,
                u.urgency_prob * 500.0,
                u.rank,
            )
            for u in self.urgency.items
        ]
        packer = TierDiversityPacker(PackerConfig())
        out_orig = packer.rerank_and_pack(
            tickets=self.ingested.accepted,
            urgency_items=self.urgency.items,
            sightline_scores=self.sight.scores,
            bias_registry=self.registry,
            top_k=8,
        )
        out_scaled = packer.rerank_and_pack(
            tickets=self.ingested.accepted,
            urgency_items=scaled_urgency,
            sightline_scores=self.sight.scores,
            bias_registry=self.registry,
            top_k=8,
        )
        self.assertEqual(
            [s.ticket_id for s in out_orig.ranked_seats],
            [s.ticket_id for s in out_scaled.ranked_seats],
        )
        for left, right in zip(out_orig.ranked_seats, out_scaled.ranked_seats):
            self.assertAlmostEqual(left.final_score, right.final_score, places=10)

        # Confirm naive uncalibrated sum is dominated by 500x channel
        naive = naive_uncalibrated_sum_order(
            {
                "urgency": {u.ticket_id: u.urgency_prob for u in scaled_urgency},
                "sightline": {s.ticket_id: s.calibrated_prob for s in self.sight.scores},
            }
        )
        self.assertEqual(naive[0], scaled_urgency[0].ticket_id)

    def test_trap50_ips_debiasing_lifts_high_quality_tail_seat(self) -> None:
        """TRAP-50: Enabling IPS inverse-propensity debiasing lifts under-exposed high-quality tail seat."""
        head = SeatTicket(
            "T-HEAD", "P1", "音乐会", "2026-12-03T11:30:00Z", "2026-12-03T11:30:00Z", "2026-12-03T11:30Z",
            90.0, "ORCHESTRA_A", "F1_STALLS", "A1", Decimal("400"), Decimal("160"), 0.60, 3, 1, (0.9, 0.9),
        )
        tail = SeatTicket(
            "T-TAIL", "P1", "音乐会", "2026-12-03T11:30:00Z", "2026-12-03T11:30:00Z", "2026-12-03T11:30Z",
            90.0, "MEZZANINE_B", "F2_DRESS", "B8", Decimal("400"), Decimal("160"), 0.60, 3, 9, (0.9, 0.9),
        )
        urg = [
            UrgencyScoreItem("T-HEAD", "2026-12-03T11:30Z", 90.0, 0.5, 0.9, 3.2, 0.51, 1),
            UrgencyScoreItem("T-TAIL", "2026-12-03T11:30Z", 90.0, 0.5, 0.9, 3.1, 0.49, 2),
        ]
        sight = [
            SightlineScore("T-TAIL", 2, 0.95, 2.6, -2.6, 0.99, 0.84, 0.4, -2.0, OodStatus.IN_DISTRIBUTION),
            SightlineScore("T-HEAD", 2, 0.94, 2.5, -2.5, 0.99, 0.83, 0.4, -2.0, OodStatus.IN_DISTRIBUTION),
        ]
        p_no_ips = TierDiversityPacker(PackerConfig(enable_ips_debiasing=False))
        p_ips = TierDiversityPacker(PackerConfig(enable_ips_debiasing=True))

        r_no_ips = p_no_ips.rerank_and_pack(
            tickets=[head, tail], urgency_items=urg, sightline_scores=sight, bias_registry=self.registry, top_k=2
        )
        r_ips = p_ips.rerank_and_pack(
            tickets=[head, tail], urgency_items=urg, sightline_scores=sight, bias_registry=self.registry, top_k=2
        )
        self.assertEqual(r_ips.ranked_seats[0].ticket_id, "T-TAIL")
        self.assertGreater(r_ips.ranked_seats[0].ips_multiplier, r_no_ips.ranked_seats[0].ips_multiplier)

    def test_diversity_packer_enforces_tier_and_floor_caps_and_drops_ood(self) -> None:
        packer = TierDiversityPacker(PackerConfig(max_per_tier=2, max_per_floor=3))
        outcome = packer.rerank_and_pack(
            tickets=self.ingested.accepted,
            urgency_items=self.urgency.items,
            sightline_scores=self.sight.scores,
            bias_registry=self.registry,
            top_k=8,
            strict_caps=True,
        )
        self.assertEqual(outcome.status, PackStatus.OK)
        self.assertIn("TKT-DIRTY-OOD", outcome.ood_rejected_ids)
        self.assertNotIn("TKT-DIRTY-OOD", {s.ticket_id for s in outcome.ranked_seats})
        for count in outcome.tier_distribution.values():
            self.assertLessEqual(count, 2)
        for count in outcome.floor_distribution.values():
            self.assertLessEqual(count, 3)

    def test_trap43_empty_pool_and_all_ood_return_explicit_status(self) -> None:
        """TRAP-43: Empty pool and all-OOD candidate sets return safe status codes without division by zero."""
        packer = TierDiversityPacker()
        empty_res = packer.rerank_and_pack(
            tickets=(), urgency_items=(), sightline_scores=(), bias_registry=self.registry, top_k=5
        )
        self.assertEqual(empty_res.status, PackStatus.EMPTY_POOL)

        ood_only = [t for t in self.ingested.accepted if t.ticket_id == "TKT-DIRTY-OOD"]
        ood_scores = SightlineAcousticScorer().score_tickets(ood_only)
        all_ood_res = packer.rerank_and_pack(
            tickets=ood_only,
            urgency_items=score_pool_urgency(ood_only).items,
            sightline_scores=ood_scores.scores,
            bias_registry=self.registry,
            top_k=5,
        )
        self.assertEqual(all_ood_res.status, PackStatus.ALL_OOD_REJECTED)
        self.assertEqual(all_ood_res.ranked_seats, ())

    def test_trap43_all_negative_eval_bucket_avoids_zero_division(self) -> None:
        """TRAP-43: Evaluation on all-negative and empty-prediction sessions reports safe metrics."""
        report = evaluate_rerank_metrics(
            truth_by_session={"sess_1": [], "sess_2": []},
            ranked_by_session={"sess_1": [("TKT-SYM-101", 0.88)], "sess_2": []},
            k=5,
        )
        self.assertTrue(report.all_negative_bucket)
        self.assertEqual(report.metric_status, "ALL_NEGATIVE_BUCKET")
        self.assertEqual(report.empty_positive_sessions, 2)
        self.assertEqual(report.empty_prediction_sessions, 1)
        self.assertEqual(report.pr_auc, 0.0)
        self.assertEqual(report.mean_ndcg, 0.0)

    def test_eval_metrics_mixed_sessions_computes_positive_pr_auc_and_ndcg(self) -> None:
        report = evaluate_rerank_metrics(
            truth_by_session={"s1": ["T1", "T3"], "s2": []},
            ranked_by_session={
                "s1": [("T1", 0.95), ("T2", 0.70), ("T3", 0.65)],
                "s2": [("T9", 0.20)],
            },
            k=3,
            exclude_empty_positives=True,
        )
        self.assertEqual(report.metric_status, "PARTIAL_EMPTY_POSITIVES")
        self.assertGreater(report.mean_ndcg, 0.8)
        self.assertGreater(report.pr_auc, 0.7)


if __name__ == "__main__":
    unittest.main()
