from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from concert_seat_rerank.seat_bias_estimator import PropensityRegistry
from concert_seat_rerank.showtime_pool_ingest import SeatTicket
from concert_seat_rerank.sightline_scorer import SightlineScore
from concert_seat_rerank.urgency_decay_model import UrgencyScoreItem

from .types import (
    ChannelBreakdown,
    PackStatus,
    PackedSeatItem,
    PackerConfig,
    RerankEvalReport,
    RerankOutcome,
)


def rank_quantile_table(items: Sequence[tuple[str, float]]) -> dict[str, tuple[int, float, float]]:
    if not items:
        return {}
    sorted_pairs = sorted(items, key=lambda pair: (-pair[1], pair[0]))
    total = len(sorted_pairs)
    table: dict[str, tuple[int, float, float]] = {}
    for rank_idx, (key, raw_score) in enumerate(sorted_pairs, start=1):
        quantile = (total - rank_idx + 1) / total
        table[key] = (rank_idx, raw_score, quantile)
    return table


def naive_uncalibrated_sum_order(channels: Mapping[str, Mapping[str, float]]) -> list[str]:
    sums: dict[str, float] = {}
    for ch_map in channels.values():
        for key, val in ch_map.items():
            sums[key] = sums.get(key, 0.0) + float(val)
    return sorted(sums.keys(), key=lambda key: (-sums[key], key))


def compute_rerank_pr_auc(scored_truth: Sequence[tuple[float, int]]) -> tuple[float, str]:
    positives = sum(1 for _, lbl in scored_truth if lbl > 0)
    if positives == 0:
        return 0.0, "NO_POSITIVE_LABELS"
    ordered = sorted(scored_truth, key=lambda item: (-item[0], -item[1]))
    tp = 0
    fp = 0
    prev_r = 0.0
    prev_p = 1.0
    auc = 0.0
    for _, lbl in ordered:
        if lbl > 0:
            tp += 1
        else:
            fp += 1
        p = tp / (tp + fp)
        r = tp / positives
        auc += (r - prev_r) * (0.5 * (p + prev_p))
        prev_r = r
        prev_p = p
    return max(0.0, min(1.0, auc)), "OK"


def evaluate_rerank_metrics(
    truth_by_session: Mapping[str, Iterable[str]],
    ranked_by_session: Mapping[str, Sequence[tuple[str, float]]],
    *,
    k: int = 5,
    exclude_empty_positives: bool = True,
) -> RerankEvalReport:
    session_ids = sorted(set(truth_by_session.keys()) | set(ranked_by_session.keys()))
    empty_pos = 0
    empty_pred = 0
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    f1_vals: list[float] = []
    ndcg_vals: list[float] = []
    pr_pairs: list[tuple[float, int]] = []

    for sid in session_ids:
        positives = set(truth_by_session.get(sid, ()))
        preds = list(ranked_by_session.get(sid, ()))[: max(0, k)]
        pred_ids = [tid for tid, _ in preds]

        for tid, score in preds:
            pr_pairs.append((float(score), 1 if tid in positives else 0))

        if not preds:
            empty_pred += 1

        if not positives:
            empty_pos += 1
            micro_fp += len(pred_ids)
            if not exclude_empty_positives:
                f1_vals.append(0.0)
                ndcg_vals.append(0.0)
            continue

        tp = sum(1 for tid in pred_ids if tid in positives)
        fp = len(pred_ids) - tp
        fn = len(positives) - tp
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn

        prec = tp / len(pred_ids) if pred_ids else 0.0
        rec = tp / len(positives)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        f1_vals.append(f1)

        dcg = sum(
            1.0 / math.log2(rank_i + 1.0)
            for rank_i, tid in enumerate(pred_ids, start=1)
            if tid in positives
        )
        idcg = sum(1.0 / math.log2(rank_i + 1.0) for rank_i in range(1, min(len(positives), max(0, k)) + 1))
        ndcg_vals.append((dcg / idcg) if idcg > 0.0 else 0.0)

    all_neg = empty_pos == len(session_ids)
    pr_auc, pr_status = compute_rerank_pr_auc(pr_pairs)
    micro_denom = 2 * micro_tp + micro_fp + micro_fn
    micro_f1 = (2.0 * micro_tp / micro_denom) if micro_denom > 0 else 0.0

    if not f1_vals:
        return RerankEvalReport(
            session_count=len(session_ids),
            empty_positive_sessions=empty_pos,
            empty_prediction_sessions=empty_pred,
            all_negative_bucket=all_neg,
            metric_status="ALL_NEGATIVE_BUCKET" if all_neg else pr_status,
            macro_f1=0.0,
            micro_f1=micro_f1,
            mean_ndcg=0.0,
            pr_auc=pr_auc,
        )

    return RerankEvalReport(
        session_count=len(session_ids),
        empty_positive_sessions=empty_pos,
        empty_prediction_sessions=empty_pred,
        all_negative_bucket=all_neg,
        metric_status="OK" if empty_pos == 0 else "PARTIAL_EMPTY_POSITIVES",
        macro_f1=sum(f1_vals) / len(f1_vals),
        micro_f1=micro_f1,
        mean_ndcg=sum(ndcg_vals) / len(ndcg_vals),
        pr_auc=pr_auc,
    )


class TierDiversityPacker:
    def __init__(self, config: PackerConfig | None = None) -> None:
        self.config = config or PackerConfig()
        self._policy_digest = hashlib.sha256(
            json.dumps(self.config.as_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    @property
    def policy_digest(self) -> str:
        return self._policy_digest

    def rerank_and_pack(
        self,
        *,
        tickets: Sequence[SeatTicket],
        urgency_items: Sequence[UrgencyScoreItem],
        sightline_scores: Sequence[SightlineScore],
        bias_registry: PropensityRegistry,
        top_k: int = 8,
        strict_caps: bool = True,
    ) -> RerankOutcome:
        if not tickets or top_k <= 0:
            return RerankOutcome(
                status=PackStatus.EMPTY_POOL,
                policy_digest=self._policy_digest,
                bias_model_version=bias_registry.model_version,
                ood_rejected_ids=(),
                deferred_by_diversity_ids=(),
                tier_distribution={},
                floor_distribution={},
                ranked_seats=(),
            )

        urgency_by_id = {u.ticket_id: u for u in urgency_items}
        sight_by_id = {s.ticket_id: s for s in sightline_scores}

        ood_rejected: list[str] = []
        eligible: list[SeatTicket] = []
        for seat in tickets:
            s_score = sight_by_id.get(seat.ticket_id)
            if s_score is not None and s_score.ood_rejected:
                ood_rejected.append(seat.ticket_id)
                continue
            eligible.append(seat)

        if not eligible:
            return RerankOutcome(
                status=PackStatus.ALL_OOD_REJECTED,
                policy_digest=self._policy_digest,
                bias_model_version=bias_registry.model_version,
                ood_rejected_ids=tuple(sorted(ood_rejected)),
                deferred_by_diversity_ids=(),
                tier_distribution={},
                floor_distribution={},
                ranked_seats=(),
            )

        urgency_raw = [
            (seat.ticket_id, urgency_by_id[seat.ticket_id].urgency_prob)
            for seat in eligible
            if seat.ticket_id in urgency_by_id
        ]
        sight_raw = [
            (seat.ticket_id, sight_by_id[seat.ticket_id].calibrated_prob)
            for seat in eligible
            if seat.ticket_id in sight_by_id
        ]
        value_raw = [(seat.ticket_id, seat.discount_ratio) for seat in eligible]

        tables = {
            "urgency": rank_quantile_table(urgency_raw),
            "sightline": rank_quantile_table(sight_raw),
            "value": rank_quantile_table(value_raw),
        }
        weights = {
            "urgency": float(self.config.urgency_weight),
            "sightline": float(self.config.sightline_weight),
            "value": float(self.config.value_weight),
        }

        rrf_k = max(1, int(self.config.rrf_k))
        max_rrf = 1.0 / (rrf_k + 1.0)
        q_alpha = max(0.0, min(1.0, float(self.config.quantile_alpha)))

        scored_pool: list[tuple[float, float, str, SeatTicket, float, float, tuple[ChannelBreakdown, ...]]] = []
        for seat in eligible:
            contribs: list[ChannelBreakdown] = []
            base_sum = 0.0
            for ch_name in ("urgency", "sightline", "value"):
                entry = tables[ch_name].get(seat.ticket_id)
                if entry is None:
                    continue
                ch_rank, raw_val, q_val = entry
                rrf_val = 1.0 / (rrf_k + ch_rank)
                rrf_norm = rrf_val / max_rrf
                cal_val = (1.0 - q_alpha) * rrf_norm + q_alpha * q_val
                base_sum += weights[ch_name] * cal_val
                contribs.append(
                    ChannelBreakdown(
                        channel=ch_name,
                        raw_value=raw_val,
                        channel_rank=ch_rank,
                        rrf_component=rrf_val,
                        quantile_component=q_val,
                        calibrated_value=cal_val,
                    )
                )

            ips_mult = (
                bias_registry.compute_ips(seat.exposure_slot).damped_multiplier
                if self.config.enable_ips_debiasing
                else 1.0
            )
            final_score = base_sum * ips_mult
            scored_pool.append(
                (final_score, -seat.minutes_to_curtain, seat.ticket_id, seat, ips_mult, base_sum, tuple(contribs))
            )

        scored_pool.sort(key=lambda row: (-row[0], -row[1], row[2]))

        tier_counts: dict[str, int] = {}
        floor_counts: dict[str, int] = {}
        selected_rows: list[tuple[float, float, str, SeatTicket, float, float, tuple[ChannelBreakdown, ...]]] = []
        deferred_rows: list[tuple[float, float, str, SeatTicket, float, float, tuple[ChannelBreakdown, ...]]] = []

        for row in scored_pool:
            if len(selected_rows) >= top_k:
                break
            seat = row[3]
            if (
                tier_counts.get(seat.tier, 0) >= self.config.max_per_tier
                or floor_counts.get(seat.floor, 0) >= self.config.max_per_floor
            ):
                deferred_rows.append(row)
                continue
            selected_rows.append(row)
            tier_counts[seat.tier] = tier_counts.get(seat.tier, 0) + 1
            floor_counts[seat.floor] = floor_counts.get(seat.floor, 0) + 1

        if not strict_caps and len(selected_rows) < top_k:
            for row in deferred_rows:
                if len(selected_rows) >= top_k:
                    break
                seat = row[3]
                selected_rows.append(row)
                tier_counts[seat.tier] = tier_counts.get(seat.tier, 0) + 1
                floor_counts[seat.floor] = floor_counts.get(seat.floor, 0) + 1

        selected_ids = {row[3].ticket_id for row in selected_rows}
        deferred_ids = tuple(row[3].ticket_id for row in deferred_rows if row[3].ticket_id not in selected_ids)

        packed = tuple(
            PackedSeatItem(
                rank=idx,
                ticket_id=row[3].ticket_id,
                performance_id=row[3].performance_id,
                seat_label=row[3].seat_label,
                tier=row[3].tier,
                floor=row[3].floor,
                utc_bucket_key=row[3].utc_bucket_key,
                minutes_to_curtain=row[3].minutes_to_curtain,
                benefit_price=f"{row[3].benefit_price:.2f}",
                exposure_slot=row[3].exposure_slot,
                ips_multiplier=row[4],
                fused_base_score=row[5],
                final_score=row[0],
                channels=row[6],
            )
            for idx, row in enumerate(selected_rows, start=1)
        )

        return RerankOutcome(
            status=PackStatus.OK,
            policy_digest=self._policy_digest,
            bias_model_version=bias_registry.model_version,
            ood_rejected_ids=tuple(sorted(ood_rejected)),
            deferred_by_diversity_ids=deferred_ids,
            tier_distribution=dict(sorted(tier_counts.items())),
            floor_distribution=dict(sorted(floor_counts.items())),
            ranked_seats=packed,
        )
