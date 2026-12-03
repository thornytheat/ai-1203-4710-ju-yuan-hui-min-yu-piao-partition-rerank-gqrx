from __future__ import annotations

import math
from typing import Sequence

from concert_seat_rerank.showtime_pool_ingest import SeatTicket

from .types import (
    AcousticProfile,
    BatchSightlineResult,
    CalibrationSummary,
    OodStatus,
    SightlineConfig,
    SightlineScore,
    SightlineScorerError,
)


def _binary_softmax_pos(pos_logit: float, neg_logit: float, temperature: float) -> tuple[float, float]:
    scaled_pos = pos_logit / temperature
    scaled_neg = neg_logit / temperature
    peak = max(scaled_pos, scaled_neg)
    log_z = peak + math.log(math.exp(scaled_pos - peak) + math.exp(scaled_neg - peak))
    pos_prob = math.exp(scaled_pos - log_z)
    free_energy = -temperature * log_z
    return pos_prob, free_energy


def compute_ece(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    num_bins: int = 10,
) -> float:
    if len(probabilities) != len(labels):
        raise SightlineScorerError("CALIBRATION_LENGTH_MISMATCH", "probabilities and labels lengths differ")
    total = len(probabilities)
    if total == 0:
        return 0.0
    bins = max(2, int(num_bins))
    bucket_probs: list[list[float]] = [[] for _ in range(bins)]
    bucket_labels: list[list[int]] = [[] for _ in range(bins)]

    for prob, lbl in zip(probabilities, labels):
        clamped = max(0.0, min(1.0, float(prob)))
        idx = min(bins - 1, int(clamped * bins))
        bucket_probs[idx].append(clamped)
        bucket_labels[idx].append(1 if lbl > 0 else 0)

    ece = 0.0
    for idx in range(bins):
        cnt = len(bucket_probs[idx])
        if cnt == 0:
            continue
        avg_conf = sum(bucket_probs[idx]) / cnt
        avg_acc = sum(bucket_labels[idx]) / cnt
        ece += (cnt / total) * abs(avg_acc - avg_conf)
    return ece


def _eval_nll(logits_pairs: Sequence[tuple[float, float]], labels: Sequence[int], temperature: float) -> float:
    eps = 1e-12
    total = len(logits_pairs)
    if total == 0:
        return 0.0
    loss = 0.0
    for (pos_l, neg_l), lbl in zip(logits_pairs, labels):
        prob_pos, _ = _binary_softmax_pos(pos_l, neg_l, temperature)
        p = prob_pos if lbl > 0 else (1.0 - prob_pos)
        loss -= math.log(max(eps, min(1.0, p)))
    return loss / total


def fit_temperature_scaler(
    logits_pairs: Sequence[tuple[float, float]],
    labels: Sequence[int],
    *,
    num_bins: int = 10,
) -> CalibrationSummary:
    if len(logits_pairs) != len(labels) or not logits_pairs:
        raise SightlineScorerError("EMPTY_CALIBRATION_SET", "Need non-empty matching logits_pairs and labels")

    raw_probs = [_binary_softmax_pos(p, n, 1.0)[0] for p, n in logits_pairs]
    ece_before = compute_ece(raw_probs, labels, num_bins=num_bins)
    nll_before = _eval_nll(logits_pairs, labels, 1.0)

    # Coarse logarithmic grid search followed by golden-section refinement
    best_t = 1.0
    best_nll = nll_before
    grid = [0.25 * (1.12 ** step) for step in range(36)]
    for cand_t in grid:
        cand_nll = _eval_nll(logits_pairs, labels, cand_t)
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_t = cand_t

    low = max(0.15, best_t / 1.25)
    high = min(12.0, best_t * 1.25)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(28):
        m1 = high - phi * (high - low)
        m2 = low + phi * (high - low)
        if _eval_nll(logits_pairs, labels, m1) < _eval_nll(logits_pairs, labels, m2):
            high = m2
        else:
            low = m1
    opt_t = 0.5 * (low + high)
    opt_nll = _eval_nll(logits_pairs, labels, opt_t)
    cal_probs = [_binary_softmax_pos(p, n, opt_t)[0] for p, n in logits_pairs]
    ece_after = compute_ece(cal_probs, labels, num_bins=num_bins)

    return CalibrationSummary(
        optimal_temperature=opt_t,
        ece_before=ece_before,
        ece_after=ece_after,
        nll_before=nll_before,
        nll_after=opt_nll,
        sample_count=len(logits_pairs),
    )


def pad_acoustic_batch(
    profiles: Sequence[AcousticProfile],
    *,
    pad_sentinel: float = -888.0,
) -> tuple[list[tuple[float, ...]], list[tuple[bool, ...]], int]:
    if not profiles:
        return [], [], 0
    width = max(len(prof.features) for prof in profiles)
    padded_feats: list[tuple[float, ...]] = []
    padded_masks: list[tuple[bool, ...]] = []
    for prof in profiles:
        mask = prof.resolved_mask()
        pad_len = width - len(prof.features)
        padded_feats.append(prof.features + (pad_sentinel,) * pad_len)
        padded_masks.append(mask + (False,) * pad_len)
    return padded_feats, padded_masks, width


class SightlineAcousticScorer:
    def __init__(self, config: SightlineConfig | None = None) -> None:
        self.config = config or SightlineConfig()
        if not math.isfinite(self.config.temperature) or self.config.temperature <= 0.0:
            raise SightlineScorerError("INVALID_TEMPERATURE", "temperature must be positive finite")

    def with_temperature(self, temperature: float) -> "SightlineAcousticScorer":
        updated = self.config._replace(temperature=float(temperature))
        return SightlineAcousticScorer(updated)

    def _score_masked_features(
        self,
        ticket_id: str,
        features: Sequence[float],
        valid_mask: Sequence[bool],
    ) -> SightlineScore:
        weights = self.config.feature_weights
        means = self.config.in_dist_mean
        stds = self.config.in_dist_std
        limit = min(len(features), len(valid_mask), len(weights), len(means), len(stds))

        weighted_sum = 0.0
        weight_total = 0.0
        sq_z_sum = 0.0
        valid_count = 0
        out_of_physical_bounds = False

        for idx in range(limit):
            if not valid_mask[idx]:
                continue
            val = float(features[idx])
            if not math.isfinite(val):
                raise SightlineScorerError("NON_FINITE_FEATURE", f"Feature[{idx}] for {ticket_id} is non-finite")
            if val < -0.05 or val > 1.25:
                out_of_physical_bounds = True
            w = float(weights[idx])
            weighted_sum += val * w
            weight_total += w
            std = max(1e-4, float(stds[idx]))
            z = (val - float(means[idx])) / std
            sq_z_sum += z * z
            valid_count += 1

        if valid_count == 0 or weight_total <= 0.0:
            return SightlineScore(
                ticket_id=ticket_id,
                valid_dims=0,
                raw_quality_index=0.0,
                pos_logit=0.0,
                neg_logit=0.0,
                uncalibrated_prob=0.0,
                calibrated_prob=0.0,
                ood_zscore=0.0,
                free_energy=0.0,
                ood_status=OodStatus.EMPTY_FEATURES,
            )

        quality_idx = weighted_sum / weight_total
        rms_z = math.sqrt(sq_z_sum / valid_count)
        pos_logit = 6.5 * (quality_idx - 0.55)
        neg_logit = -6.5 * (quality_idx - 0.55)
        uncal_prob, _ = _binary_softmax_pos(pos_logit, neg_logit, 1.0)
        cal_prob, free_energy = _binary_softmax_pos(pos_logit, neg_logit, self.config.temperature)

        is_ood = out_of_physical_bounds or (rms_z > self.config.ood_zscore_threshold)
        if is_ood:
            return SightlineScore(
                ticket_id=ticket_id,
                valid_dims=valid_count,
                raw_quality_index=quality_idx,
                pos_logit=pos_logit,
                neg_logit=neg_logit,
                uncalibrated_prob=uncal_prob,
                calibrated_prob=0.0,
                ood_zscore=rms_z,
                free_energy=free_energy,
                ood_status=OodStatus.OOD_REJECTED,
            )

        return SightlineScore(
            ticket_id=ticket_id,
            valid_dims=valid_count,
            raw_quality_index=quality_idx,
            pos_logit=pos_logit,
            neg_logit=neg_logit,
            uncalibrated_prob=uncal_prob,
            calibrated_prob=cal_prob,
            ood_zscore=rms_z,
            free_energy=free_energy,
            ood_status=OodStatus.IN_DISTRIBUTION,
        )

    def evaluate_single(self, profile: AcousticProfile) -> SightlineScore:
        return self._score_masked_features(
            profile.ticket_id,
            profile.features,
            profile.resolved_mask(),
        )

    def evaluate_batch(self, profiles: Sequence[AcousticProfile]) -> BatchSightlineResult:
        padded_feats, padded_masks, width = pad_acoustic_batch(
            profiles,
            pad_sentinel=self.config.pad_sentinel,
        )
        results = tuple(
            self._score_masked_features(prof.ticket_id, padded_feats[idx], padded_masks[idx])
            for idx, prof in enumerate(profiles)
        )
        return BatchSightlineResult(
            batch_size=len(profiles),
            padded_width=width,
            scores=results,
        )

    def score_tickets(self, tickets: Sequence[SeatTicket]) -> BatchSightlineResult:
        profiles = [
            AcousticProfile(ticket_id=seat.ticket_id, features=seat.sightline_features)
            for seat in tickets
        ]
        return self.evaluate_batch(profiles)
