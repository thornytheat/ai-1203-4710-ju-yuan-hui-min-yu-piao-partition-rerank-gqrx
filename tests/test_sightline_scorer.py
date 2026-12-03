from __future__ import annotations

import json
import unittest
from pathlib import Path

from concert_seat_rerank.sightline_scorer import (
    AcousticProfile,
    OodStatus,
    SightlineAcousticScorer,
    SightlineConfig,
    SightlineScorerError,
    compute_ece,
    fit_temperature_scaler,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestSightlineScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.holdout = json.loads((DATA_DIR / "calibration_holdout.json").read_text(encoding="utf-8"))
        cls.pairs = [(float(s["logits"][0]), float(s["logits"][1])) for s in cls.holdout["holdout_samples"]]
        cls.labels = [int(s["label"]) for s in cls.holdout["holdout_samples"]]

    def test_trap44_temperature_scaling_reduces_ece_and_nll(self) -> None:
        """TRAP-44: Temperature scaling calibration significantly reduces ECE and NLL on holdout logits."""
        summary = fit_temperature_scaler(self.pairs, self.labels)
        self.assertGreater(summary.optimal_temperature, 1.0)
        self.assertLess(summary.ece_after, summary.ece_before)
        self.assertLess(summary.nll_after, summary.nll_before)

    def test_trap44_synthetic_ood_feature_vector_explicitly_rejected(self) -> None:
        """TRAP-44: Synthetic OOD noise vector triggers OOD_REJECTED instead of 0.99 overconfidence."""
        scorer = SightlineAcousticScorer(
            SightlineConfig(
                in_dist_mean=tuple(self.holdout["in_distribution_mean"]),
                in_dist_std=tuple(self.holdout["in_distribution_std"]),
                temperature=2.2,
                ood_zscore_threshold=3.5,
            )
        )
        ood_profile = AcousticProfile("TKT-SYNTH-OOD", (9.8, -6.4, 12.1, -8.5, 7.2, 11.0))
        normal_profile = AcousticProfile("TKT-IN-DIST", (0.92, 0.94, 0.89, 0.88, 0.85, 0.87))

        ood_score = scorer.evaluate_single(ood_profile)
        normal_score = scorer.evaluate_single(normal_profile)

        self.assertEqual(ood_score.ood_status, OodStatus.OOD_REJECTED)
        self.assertTrue(ood_score.ood_rejected)
        self.assertEqual(ood_score.calibrated_prob, 0.0)
        self.assertGreater(ood_score.ood_zscore, 3.5)

        self.assertEqual(normal_score.ood_status, OodStatus.IN_DISTRIBUTION)
        self.assertFalse(normal_score.ood_rejected)
        self.assertGreater(normal_score.calibrated_prob, 0.5)

    def test_trap53_batch1_equals_mixed_length_batch8_with_padding(self) -> None:
        """TRAP-53: Single-item scoring matches dynamically padded batch=8 scoring within <1e-6."""
        scorer = SightlineAcousticScorer(SightlineConfig(temperature=2.0, pad_sentinel=-888.0))
        profiles = [
            AcousticProfile("S-1", (0.94, 0.92)),
            AcousticProfile("S-2", (0.88, 0.91, 0.85)),
            AcousticProfile("S-3", (0.84, 0.89, 0.80, 0.82)),
            AcousticProfile("S-4", (0.95, 0.96, 0.93, 0.91, 0.88)),
            AcousticProfile("S-5", (0.91, 0.90, 0.86, 0.88, 0.84, 0.89)),
            AcousticProfile("S-6", (0.78, 0.87, 0.79)),
            AcousticProfile("S-7", (0.82, 0.88, 0.81, 0.83, 0.80, 0.82)),
            AcousticProfile("S-8", (0.93, 0.90)),
        ]
        batch_out = scorer.evaluate_batch(profiles)
        self.assertEqual(batch_out.batch_size, 8)
        self.assertEqual(batch_out.padded_width, 6)

        for idx, prof in enumerate(profiles):
            single = scorer.evaluate_single(prof)
            batched = batch_out.scores[idx]
            self.assertEqual(single.valid_dims, batched.valid_dims)
            self.assertEqual(single.ood_status, batched.ood_status)
            self.assertLess(abs(single.raw_quality_index - batched.raw_quality_index), 1e-6)
            self.assertLess(abs(single.calibrated_prob - batched.calibrated_prob), 1e-6)
            self.assertLess(abs(single.ood_zscore - batched.ood_zscore), 1e-6)

    def test_empty_features_marked_non_in_distribution(self) -> None:
        scorer = SightlineAcousticScorer()
        res = scorer.evaluate_single(AcousticProfile("TKT-EMPTY", ()))
        self.assertEqual(res.ood_status, OodStatus.EMPTY_FEATURES)
        self.assertTrue(res.ood_rejected)

    def test_ece_zero_for_perfectly_calibrated_predictions(self) -> None:
        ece = compute_ece([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], num_bins=5)
        self.assertAlmostEqual(ece, 0.0, places=9)

    def test_invalid_mask_and_non_finite_feature_rejected(self) -> None:
        scorer = SightlineAcousticScorer()
        with self.assertRaises(SightlineScorerError):
            scorer.evaluate_single(AcousticProfile("BAD-MASK", (0.9, 0.8), (True,)))
        with self.assertRaises(SightlineScorerError):
            scorer.evaluate_single(AcousticProfile("BAD-NAN", (0.9, float("nan"))))


if __name__ == "__main__":
    unittest.main()
