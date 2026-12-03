from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

from concert_seat_rerank.boxoffice_trace import BoxOfficeTraceLedger, verify_trace_export
from concert_seat_rerank.quota_conservation import (
    allocate_decimal_budget,
    allocate_integer_quota,
    naive_rounded_budget_drift,
)
from concert_seat_rerank.seat_bias_estimator import StaleBiasVersionError
from concert_seat_rerank.showtime_pool_ingest import (
    DEFAULT_FLOORS,
    DEFAULT_TIERS,
    floor_utc_bucket,
    ingest_ticket_pool,
    parse_utc_timestamp,
)
from concert_seat_rerank.sightline_scorer import (
    AcousticProfile,
    SightlineAcousticScorer,
    SightlineConfig,
    fit_temperature_scaler,
)
from concert_seat_rerank.tier_diversity_packer import (
    PackerConfig,
    TierDiversityPacker,
    evaluate_rerank_metrics,
)
from concert_seat_rerank.urgency_decay_model import (
    UrgencyConfig,
    safe_softmax,
    score_pool_urgency,
)
from concert_seat_rerank.venue_store import VenueStateStore


class RuntimeConfigPaths(NamedTuple):
    db_path: Path
    data_dir: Path
    config_dir: Path

    @classmethod
    def from_env(
        cls,
        *,
        db_path: str | Path | None = None,
        data_dir: str | Path | None = None,
        config_dir: str | Path | None = None,
    ) -> "RuntimeConfigPaths":
        root_dir = Path(__file__).resolve().parents[2]
        resolved_data = Path(
            data_dir or os.environ.get("CONCERT_RERANK_DATA_DIR") or (root_dir / "sample_data")
        )
        resolved_cfg = Path(
            config_dir or os.environ.get("CONCERT_RERANK_CONFIG_DIR") or (root_dir / "configs")
        )
        resolved_db = Path(
            db_path or os.environ.get("CONCERT_RERANK_DB") or (root_dir / "runtime_data" / "boxoffice_state.db")
        )
        return cls(db_path=resolved_db, data_dir=resolved_data, config_dir=resolved_cfg)


class ConcertRerankApp:
    def __init__(self, paths: RuntimeConfigPaths) -> None:
        self.paths = paths
        self.store = VenueStateStore(paths.db_path)
        self.ledger = BoxOfficeTraceLedger(paths.db_path)
        self._policy = self._load_json(paths.config_dir / "rerank_policy.json")
        self._venue_cfg = self._load_json(paths.config_dir / "venue_quotas.json")

    @staticmethod
    def _load_json(path: Path) -> dict[str, object]:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def initialize_pool(self, *, overwrite: bool = False) -> dict[str, object]:
        summary = self.store.load_seed_files(
            tickets_path=self.paths.data_dir / "showtime_tickets.json",
            propensity_path=self.paths.data_dir / "propensity_model.json",
            subsidy_path=self.paths.data_dir / "subsidy_campaigns.json",
            calibration_path=self.paths.data_dir / "calibration_holdout.json",
            overwrite=overwrite,
        )
        reg = self.store.fetch_propensity_registry()
        self.ledger.archive_bias_snapshot(reg.snapshot())
        return summary

    def _ensure_ready(self) -> None:
        if not self.store.is_initialized():
            self.initialize_pool(overwrite=False)

    def _build_sightline_scorer(self) -> tuple[SightlineAcousticScorer, dict[str, object]]:
        holdout = self.store.fetch_calibration_holdout()
        sight_cfg = self._policy.get("sightline")
        weights = tuple(
            float(x)
            for x in (
                sight_cfg.get("feature_weights", (0.30, 0.24, 0.20, 0.14, 0.08, 0.04))
                if isinstance(sight_cfg, Mapping)
                else (0.30, 0.24, 0.20, 0.14, 0.08, 0.04)
            )
        )
        mean = tuple(float(x) for x in holdout.get("in_distribution_mean", (0.87, 0.89, 0.84, 0.85, 0.82, 0.84)))
        std = tuple(float(x) for x in holdout.get("in_distribution_std", (0.06, 0.05, 0.06, 0.05, 0.05, 0.05)))
        ood_thr = float(sight_cfg.get("ood_zscore_threshold", 3.5)) if isinstance(sight_cfg, Mapping) else 3.5
        temp = float(sight_cfg.get("default_temperature", 1.85)) if isinstance(sight_cfg, Mapping) else 1.85

        cal_report: dict[str, object] = {}
        samples = holdout.get("holdout_samples")
        if isinstance(samples, list) and samples:
            pairs = [(float(s["logits"][0]), float(s["logits"][1])) for s in samples]
            labels = [int(s["label"]) for s in samples]
            cal_summary = fit_temperature_scaler(pairs, labels)
            temp = cal_summary.optimal_temperature
            cal_report = cal_summary.as_record()

        scorer = SightlineAcousticScorer(
            SightlineConfig(
                feature_weights=weights,
                in_dist_mean=mean,
                in_dist_std=std,
                temperature=temp,
                ood_zscore_threshold=ood_thr,
            )
        )
        return scorer, cal_report

    def run_rerank(
        self,
        *,
        raw_tickets: Sequence[Mapping[str, object]] | None = None,
        reference_iso: str | None = None,
        top_k: int = 8,
        strict_caps: bool = True,
    ) -> dict[str, object]:
        self._ensure_ready()
        stored_ref, venue_name, stored_tickets = self.store.fetch_ticket_pool_doc()
        tickets_input = list(raw_tickets) if raw_tickets is not None else stored_tickets
        ref_time = reference_iso or stored_ref

        bucket_min = int(self._policy.get("bucket_minutes", 15))
        valid_tiers = frozenset(self._venue_cfg.get("valid_tiers", DEFAULT_TIERS))
        valid_floors = frozenset(self._venue_cfg.get("valid_floors", DEFAULT_FLOORS))

        ingest_res = ingest_ticket_pool(
            tickets_input,
            reference_iso=ref_time,
            bucket_minutes=bucket_min,
            valid_tiers=valid_tiers,
            valid_floors=valid_floors,
        )

        urg_section = self._policy.get("urgency")
        urg_cfg = UrgencyConfig(
            half_life_minutes=float(urg_section.get("half_life_minutes", 90.0)) if isinstance(urg_section, Mapping) else 90.0,
            softmax_temperature=float(urg_section.get("softmax_temperature", 1.1)) if isinstance(urg_section, Mapping) else 1.1,
            scarcity_slope=float(urg_section.get("scarcity_slope", 1.6)) if isinstance(urg_section, Mapping) else 1.6,
        )
        urgency_out = score_pool_urgency(ingest_res.accepted, config=urg_cfg)

        sight_scorer, calibration_summary = self._build_sightline_scorer()
        sight_batch = sight_scorer.score_tickets(ingest_res.accepted)

        bias_registry = self.store.fetch_propensity_registry()
        bias_snap = bias_registry.snapshot()

        pack_section = self._policy.get("packer")
        ch_w = pack_section.get("channel_weights", {}) if isinstance(pack_section, Mapping) else {}
        packer_cfg = PackerConfig(
            rrf_k=int(pack_section.get("rrf_k", 25)) if isinstance(pack_section, Mapping) else 25,
            quantile_alpha=float(pack_section.get("quantile_alpha", 0.40)) if isinstance(pack_section, Mapping) else 0.40,
            urgency_weight=float(ch_w.get("urgency", 0.36)) if isinstance(ch_w, Mapping) else 0.36,
            sightline_weight=float(ch_w.get("sightline", 0.42)) if isinstance(ch_w, Mapping) else 0.42,
            value_weight=float(ch_w.get("value", 0.22)) if isinstance(ch_w, Mapping) else 0.22,
            max_per_tier=int(pack_section.get("max_per_tier", 2)) if isinstance(pack_section, Mapping) else 2,
            max_per_floor=int(pack_section.get("max_per_floor", 3)) if isinstance(pack_section, Mapping) else 3,
            enable_ips_debiasing=(
                bool(pack_section.get("enable_ips_debiasing", True))
                if isinstance(pack_section, Mapping)
                else True
            ),
        )
        packer = TierDiversityPacker(packer_cfg)
        rerank_out = packer.rerank_and_pack(
            tickets=ingest_res.accepted,
            urgency_items=urgency_out.items,
            sightline_scores=sight_batch.scores,
            bias_registry=bias_registry,
            top_k=top_k,
            strict_caps=strict_caps,
        )

        campaign = self.store.fetch_subsidy_campaign()
        tier_weights = campaign.get("tier_weights") or {"ORCHESTRA_A": "3", "MEZZANINE_B": "3", "BALCONY_C": "3", "BOX_SIDE": "1"}
        budget_plan = allocate_decimal_budget(
            str(campaign.get("total_budget_cny", "1000.00")),
            tier_weights,
            campaign_id=str(campaign.get("campaign_id", "CULTURE-SUBSIDY")),
            currency=str(self._venue_cfg.get("subsidy_currency", "CNY")),
            precision=str(self._venue_cfg.get("subsidy_precision", "0.01")),
        )
        quota_plan = allocate_integer_quota(
            int(campaign.get("total_quota_tickets", max(1, top_k))),
            tier_weights,
            campaign_id=str(campaign.get("campaign_id", "CULTURE-SUBSIDY")),
        )

        ledger_entry = self.ledger.append_rerank_run(
            reference_utc_iso=ingest_res.reference_utc_iso,
            pool_digest=ingest_res.pool_digest,
            bias_snapshot=bias_snap,
            rerank_outcome=rerank_out,
            budget_plan=budget_plan,
            quota_plan=quota_plan,
            quarantined_count=len(ingest_res.quarantined),
        )
        return {
            "venue_name": venue_name,
            "run_id": ledger_entry.run_id,
            "ingest": ingest_res.as_record(),
            "calibration": calibration_summary,
            "bias_model": bias_snap.as_record(),
            "rerank": rerank_out.as_record(),
            "budget_allocation": budget_plan.as_record(),
            "quota_allocation": quota_plan.as_record(),
        }

    def publish_propensity(
        self,
        *,
        expected_version: int,
        slot_updates: Mapping[int, float] | None = None,
        decay_gamma: float | None = None,
        min_propensity: float | None = None,
        updated_by: str = "boxoffice_ops",
    ) -> dict[str, object]:
        self._ensure_ready()
        snap = self.store.commit_propensity_revision(
            expected_version=expected_version,
            slot_updates=slot_updates,
            decay_gamma=decay_gamma,
            min_propensity=min_propensity,
            updated_by=updated_by,
        )
        self.ledger.archive_bias_snapshot(snap)
        return snap.as_record()

    def export_ledger_snapshot(self, output_path: str | Path) -> dict[str, object]:
        self._ensure_ready()
        receipt = self.ledger.dump_atomic_json(output_path)
        valid, reason = verify_trace_export(output_path)
        data = receipt.as_record()
        data["seal_verified"] = valid
        data["verify_reason"] = reason
        return data

    def verify_all_traps(self) -> dict[str, object]:
        self._ensure_ready()
        results: dict[str, object] = {}

        # TRAP-11: mixed Z and +08:00 land in identical UTC bucket
        dt_z = parse_utc_timestamp("2026-12-03T11:30:00Z")
        dt_bj = parse_utc_timestamp("2026-12-03T19:30:00+08:00")
        b_z = floor_utc_bucket(dt_z, bucket_minutes=15)
        b_bj = floor_utc_bucket(dt_bj, bucket_minutes=15)
        results["trap11_utc_bucketing"] = {
            "passed": dt_z == dt_bj and b_z == b_bj,
            "utc_bucket_z": b_z,
            "utc_bucket_plus08": b_bj,
        }

        # TRAP-26: stale propensity model version rejected
        reg = self.store.fetch_propensity_registry()
        try:
            self.publish_propensity(
                expected_version=max(0, reg.model_version - 1),
                slot_updates={1: 0.99},
                updated_by="stale_probe",
            )
            results["trap26_optimistic_lock"] = {"passed": False}
        except StaleBiasVersionError as exc:
            results["trap26_optimistic_lock"] = {"passed": True, **exc.serialize()}

        # TRAP-31: extreme logits safe_softmax
        probs, log_z = safe_softmax([-500.0, 500.0, 500.0], temperature=1.0)
        results["trap31_extreme_softmax"] = {
            "passed": abs(probs[1] - 0.5) < 1e-9 and abs(probs[2] - 0.5) < 1e-9,
            "log_partition": round(log_z, 6),
        }

        # TRAP-44 + TRAP-53: ECE calibration, OOD rejection, and batch invariance
        scorer, cal_summary = self._build_sightline_scorer()
        ood_res = scorer.evaluate_single(AcousticProfile("OOD-PROBE", (9.8, -6.4, 12.1, -8.5, 7.2, 11.0)))
        mixed = [
            AcousticProfile("B1", (0.94, 0.92, 0.88)),
            AcousticProfile("B2", (0.85, 0.87, 0.83, 0.84, 0.80, 0.82)),
        ]
        batched = scorer.evaluate_batch(mixed)
        single_b1 = scorer.evaluate_single(mixed[0])
        results["trap44_calibration_and_ood"] = {
            "passed": (
                ood_res.ood_rejected
                and ood_res.calibrated_prob == 0.0
                and cal_summary.get("ece_after", 1.0) < cal_summary.get("ece_before", 0.0)
            ),
            "ood_status": ood_res.ood_status.value,
            "ece_before": cal_summary.get("ece_before"),
            "ece_after": cal_summary.get("ece_after"),
        }
        results["trap53_batch_invariance"] = {
            "passed": abs(single_b1.calibrated_prob - batched.scores[0].calibrated_prob) < 1e-6,
            "single_prob": round(single_b1.calibrated_prob, 6),
            "batched_prob": round(batched.scores[0].calibrated_prob, 6),
        }

        # TRAP-43: empty positive evaluation bucket safe
        eval_rep = evaluate_rerank_metrics(
            truth_by_session={"s1": [], "s2": []},
            ranked_by_session={"s1": [("TKT-1", 0.9)], "s2": []},
            k=5,
        )
        results["trap43_empty_positive_eval"] = {
            "passed": eval_rep.all_negative_bucket and eval_rep.metric_status == "ALL_NEGATIVE_BUCKET",
            "metric_status": eval_rep.metric_status,
            "pr_auc": eval_rep.pr_auc,
        }

        # TRAP-24: Hamilton largest remainder conservation on tricky 100.00 / 3 split
        plan = allocate_decimal_budget("100.00", {"A": "1", "B": "1", "C": "1"})
        drift = naive_rounded_budget_drift("100.00", {"A": "1", "B": "1", "C": "1"})
        results["trap24_quota_conservation"] = {
            "passed": plan.conserved and plan.allocated_total == Decimal("100.00") and drift != Decimal("0.00"),
            "allocated_total": f"{plan.allocated_total:.2f}",
            "naive_drift": f"{drift:.2f}",
        }

        return {
            "all_passed": all(bool(v.get("passed")) for v in results.values() if isinstance(v, dict)),
            "checks": results,
        }
