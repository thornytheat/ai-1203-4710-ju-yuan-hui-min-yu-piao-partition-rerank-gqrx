from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

from concert_seat_rerank.boxoffice_trace import (
    BatchLedgerEntry,
    BatchPaginationError,
    BoxOfficeTraceLedger,
    PageCursor,
    describe_decision,
    first_available_entry,
    select_page,
    verify_trace_export,
)
from concert_seat_rerank.quota_conservation import (
    allocate_decimal_budget,
    allocate_integer_quota,
    naive_rounded_budget_drift,
)
from concert_seat_rerank.seat_bias_estimator import StaleBiasVersionError
from concert_seat_rerank.showtime_pool_ingest import (
    DEFAULT_FLOORS,
    DEFAULT_TIERS,
    PerformanceStatus,
    QuarantinedTicket,
    RefundValidation,
    RefundVerdict,
    SeatTicket,
    floor_utc_bucket,
    ingest_ticket_pool,
    parse_utc_timestamp,
    validate_refund_record,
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

    # ------------------------------------------------------------------ setup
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

    def _build_packer(self) -> TierDiversityPacker:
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
        return TierDiversityPacker(packer_cfg)

    def _score_pool(
        self,
        tickets_input: Sequence[Mapping[str, object]],
        *,
        ref_time: str,
        packer: TierDiversityPacker,
    ) -> tuple[object, object, object, object]:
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
        sight_scorer, _cal = self._build_sightline_scorer()
        sight_batch = sight_scorer.score_tickets(ingest_res.accepted)
        bias_registry = self.store.fetch_propensity_registry()
        ordered, ood_rejected = packer.score_candidates(
            tickets=ingest_res.accepted,
            urgency_items=urgency_out.items,
            sightline_scores=sight_batch.scores,
            bias_registry=bias_registry,
        )
        return ingest_res, ordered, ood_rejected, bias_registry

    @staticmethod
    def _safe_reference_iso(raw: object, fallback: str) -> str:
        candidate = str(raw or "").strip()
        if not candidate:
            return fallback
        try:
            return parse_utc_timestamp(candidate).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            return fallback

    def _validate_statuses(self, statuses: Mapping[str, object] | None) -> dict[str, str]:
        if not statuses:
            return {}
        resolved: dict[str, str] = {}
        for performance_id, raw_status in statuses.items():
            raw = str(raw_status or "").strip().upper()
            try:
                resolved[str(performance_id)] = PerformanceStatus(raw).value
            except ValueError as exc:
                raise BatchPaginationError(
                    "INVALID_PERFORMANCE_STATUS",
                    f"Unrecognized performance status '{raw_status}' for '{performance_id}'",
                ) from exc
        return resolved

    def _status_aware_tickets(self, tickets: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
        """Overlay the store's lifecycle status onto candidate rows.

        Explicit statuses are persisted first, so a sold-out/cancelled
        performance stays out of later suggestions even if the upstream feed
        still lists its seats.
        """
        known = dict(self.store.fetch_performance_statuses())
        merged: list[dict[str, object]] = []
        for row in tickets:
            record = dict(row)
            pid = str(record.get("performance_id", "")).strip()
            stored = known.get(pid)
            if stored:
                record["performance_status"] = stored
            merged.append(record)
        return merged

    def _live_statuses(self) -> dict[str, str]:
        return {pid: str(status).upper() for pid, status in self.store.fetch_performance_statuses().items()}

    def _withdraw_reason(
        self,
        entry: Mapping[str, object],
        reference_iso: str,
        live_statuses: Mapping[str, str],
    ) -> str | None:
        pid = str(entry.get("performance_id", "")).strip()
        status = str(live_statuses.get(pid, entry.get("performance_status", PerformanceStatus.ON_SALE.value))).upper()
        if status == PerformanceStatus.CANCELLED.value:
            return "PERFORMANCE_CANCELLED"
        if status == PerformanceStatus.SOLD_OUT.value:
            return "PERFORMANCE_SOLD_OUT"
        curtain_raw = entry.get("curtain_utc_iso") or entry.get("raw_curtain_time")
        try:
            curtain = parse_utc_timestamp(str(curtain_raw))
            ref = parse_utc_timestamp(reference_iso)
        except Exception:
            return None
        if curtain <= ref:
            return "CURTAIN_ALREADY_STARTED"
        return None

    def _budget_and_quota(self, *, top_k: int) -> tuple[object, object]:
        campaign = self.store.fetch_subsidy_campaign()
        tier_weights = campaign.get("tier_weights") or {
            "ORCHESTRA_A": "3",
            "MEZZANINE_B": "3",
            "BALCONY_C": "3",
            "BOX_SIDE": "1",
        }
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
        return budget_plan, quota_plan

    # --------------------------------------------------------------- one-shot
    def run_rerank(
        self,
        *,
        raw_tickets: Sequence[Mapping[str, object]] | None = None,
        reference_iso: str | None = None,
        top_k: int = 8,
        strict_caps: bool = True,
        performance_statuses: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self._ensure_ready()
        stored_ref, venue_name, stored_tickets = self.store.fetch_ticket_pool_doc()
        tickets_input = list(raw_tickets) if raw_tickets is not None else stored_tickets
        ref_time = reference_iso or stored_ref

        statuses = self._validate_statuses(performance_statuses)
        if statuses:
            self.store.upsert_performance_status(statuses)
        tickets_input = self._status_aware_tickets(tickets_input)

        packer = self._build_packer()
        ingest_res, ordered, ood_rejected, bias_registry = self._score_pool(
            tickets_input, ref_time=ref_time, packer=packer
        )
        bias_snap = bias_registry.snapshot()
        rerank_out = packer.pack_order(
            ordered,
            ood_rejected=ood_rejected,
            bias_model_version=bias_registry.model_version,
            top_k=top_k,
            strict_caps=strict_caps,
        )
        budget_plan, quota_plan = self._budget_and_quota(top_k=top_k)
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
            "calibration": self._build_sightline_scorer()[1],
            "bias_model": bias_snap.as_record(),
            "rerank": rerank_out.as_record(),
            "budget_allocation": budget_plan.as_record(),
            "quota_allocation": quota_plan.as_record(),
        }

    # -------------------------------------------------------------- paginated
    def create_rerank_batch(
        self,
        *,
        raw_tickets: Sequence[Mapping[str, object]] | None = None,
        reference_iso: str | None = None,
        page_size: int = 5,
        request_id: str | None = None,
        performance_statuses: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Open an immutable batch snapshot and return its first page."""
        self._ensure_ready()
        if page_size <= 0:
            raise BatchPaginationError("INVALID_PAGE_SIZE", f"page_size must be positive, got {page_size}")

        resolved_request_id = request_id or f"REQ-{uuid.uuid4().hex[:16].upper()}"
        # Retrying the batch creation with the same request_id must not open a
        # second batch or append a second ledger row.
        existing_batch = self.ledger.fetch_batch_by_create_request(resolved_request_id)
        if existing_batch is not None:
            first_page = self.ledger.fetch_page_request(
                batch_id=existing_batch.batch_id, page_no=1, request_id=resolved_request_id
            )
            receipt = dict(first_page) if first_page else self._render_page(
                existing_batch,
                PageCursor(batch_id=existing_batch.batch_id, next_index=0, page_no=1),
                page_size=existing_batch.page_size,
                request_id=resolved_request_id,
                reference_iso=existing_batch.reference_utc_iso,
            )
            receipt["is_replay"] = True
            receipt["decision"] = {**dict(receipt.get("decision", {})), "ledger_action": "NO_OP_REPLAY"}
            receipt["ledger_action"] = "NO_OP_REPLAY"
            return {
                "venue_name": self.store.fetch_ticket_pool_doc()[1],
                "batch_id": existing_batch.batch_id,
                "run_id": existing_batch.run_id,
                "batch": existing_batch.as_record(),
                "page_receipt": receipt,
            }

        stored_ref, venue_name, stored_tickets = self.store.fetch_ticket_pool_doc()
        tickets_input = list(raw_tickets) if raw_tickets is not None else stored_tickets
        ref_time = reference_iso or stored_ref

        statuses = self._validate_statuses(performance_statuses)
        if statuses:
            self.store.upsert_performance_status(statuses)
        tickets_input = self._status_aware_tickets(tickets_input)

        packer = self._build_packer()
        ingest_res, ordered, ood_rejected, bias_registry = self._score_pool(
            tickets_input, ref_time=ref_time, packer=packer
        )
        bias_snap = bias_registry.snapshot()
        entries = tuple(item.as_snapshot_entry(rank=idx) for idx, item in enumerate(ordered, start=1))
        batch_id = "PAGE-{}-{}".format(
            datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"), uuid.uuid4().hex[:8].upper()
        )

        budget_plan, quota_plan = self._budget_and_quota(top_k=page_size)
        # One ledger row per batch: the frozen snapshot that every page slices.
        # Pages never rewrite this row, so the original ledger stays intact.
        ledger_entry = self.ledger.append_rerank_run(
            reference_utc_iso=ingest_res.reference_utc_iso,
            pool_digest=ingest_res.pool_digest,
            bias_snapshot=bias_snap,
            rerank_outcome=packer.pack_order(
                ordered,
                ood_rejected=ood_rejected,
                bias_model_version=bias_registry.model_version,
                top_k=page_size,
            ),
            budget_plan=budget_plan,
            quota_plan=quota_plan,
            quarantined_count=len(ingest_res.quarantined),
        )
        batch = BatchLedgerEntry(
            batch_id=batch_id,
            run_id=ledger_entry.run_id,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            reference_utc_iso=ingest_res.reference_utc_iso,
            pool_digest=ingest_res.pool_digest,
            bias_model_version=bias_snap.model_version,
            bias_model_digest=bias_snap.model_digest,
            policy_digest=packer.policy_digest,
            page_size=page_size,
            created_request_id=resolved_request_id,
            snapshot_entries=entries,
        )
        self.ledger.create_batch(batch)
        page = self._render_page(
            batch,
            PageCursor(batch_id=batch_id, next_index=0, page_no=1),
            page_size=page_size,
            request_id=resolved_request_id,
            reference_iso=self._safe_reference_iso(ref_time, stored_ref),
        )
        return {
            "venue_name": venue_name,
            "batch_id": batch_id,
            "run_id": ledger_entry.run_id,
            "ingest": ingest_res.as_record(),
            "bias_model": bias_snap.as_record(),
            "batch": batch.as_record(),
            "page_receipt": page,
            "budget_allocation": budget_plan.as_record(),
            "quota_allocation": quota_plan.as_record(),
        }

    def fetch_batch_page(
        self,
        *,
        batch_id: str,
        cursor_token: str | None = None,
        page_no: int | None = None,
        request_id: str | None = None,
        reference_iso: str | None = None,
        performance_statuses: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Return the next page of an existing batch; retries are idempotent."""
        self._ensure_ready()
        batch = self.ledger.fetch_batch(batch_id)
        if batch is None:
            raise BatchPaginationError("BATCH_NOT_FOUND", f"Unknown batch_id '{batch_id}'")

        statuses = self._validate_statuses(performance_statuses)
        if statuses:
            self.store.upsert_performance_status(statuses)

        if cursor_token:
            cursor = PageCursor.decode(cursor_token)
            if cursor.batch_id != batch_id:
                raise BatchPaginationError(
                    "CURSOR_BATCH_MISMATCH",
                    f"Cursor belongs to batch '{cursor.batch_id}', not '{batch_id}'",
                )
        else:
            resolved_page_no = int(page_no or 1)
            if resolved_page_no < 1:
                raise BatchPaginationError("INVALID_PAGE_NO", f"page_no must be >= 1, got {resolved_page_no}")
            cursor = PageCursor(batch_id=batch_id, next_index=0, page_no=resolved_page_no)

        resolved_request_id = request_id or f"REQ-{uuid.uuid4().hex[:16].upper()}"
        ref_iso = self._safe_reference_iso(reference_iso, batch.reference_utc_iso)

        # Idempotency: the same (batch, page, request_id) must never re-account.
        existing = self.ledger.fetch_page_request(
            batch_id=batch_id, page_no=cursor.page_no, request_id=resolved_request_id
        )
        if existing is not None:
            expected = self._page_request_digest(batch_id, cursor, resolved_request_id)
            if existing.get("request_digest") == expected:
                replay = dict(existing)
                replay["is_replay"] = True
                decision = dict(replay.get("decision", {}))
                decision["ledger_action"] = "NO_OP_REPLAY"
                replay["decision"] = decision
                replay["ledger_action"] = "NO_OP_REPLAY"
                return replay
            raise BatchPaginationError(
                "REQUEST_ID_CONFLICT",
                f"request_id '{resolved_request_id}' was already used for {batch_id} page {cursor.page_no} "
                "with a different cursor payload",
            )

        return self._render_page(
            batch,
            cursor,
            page_size=batch.page_size,
            request_id=resolved_request_id,
            reference_iso=ref_iso,
        )

    @staticmethod
    def _page_request_digest(batch_id: str, cursor: PageCursor, request_id: str) -> str:
        body = {
            "batch_id": batch_id,
            "page_no": cursor.page_no,
            "request_id": request_id,
            "next_index": cursor.next_index,
        }
        return hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _render_page(
        self,
        batch: BatchLedgerEntry,
        cursor: PageCursor,
        *,
        page_size: int,
        request_id: str,
        reference_iso: str,
    ) -> dict[str, object]:
        live_statuses = self._live_statuses()

        def _reason(entry: Mapping[str, object]) -> str | None:
            return self._withdraw_reason(entry, reference_iso, live_statuses)

        page = select_page(
            batch.snapshot_entries,
            cursor,
            page_size=page_size,
            withdraw_reason=_reason,
        )
        fresh = self._fresh_refund_candidates(batch)
        next_unread = first_available_entry(
            batch.snapshot_entries,
            start_index=page.next_index,
            withdraw_reason=_reason,
        )
        decision = self._decide_page_mode(
            batch,
            page=page,
            next_unread=next_unread,
            fresh_refunds=fresh,
            reference_iso=reference_iso,
            withdraw_reason=_reason,
        )
        receipt: dict[str, object] = {
            "batch_id": batch.batch_id,
            "page_no": cursor.page_no,
            "page_size": page_size,
            "is_replay": False,
            "request_id": request_id,
            "request_digest": self._page_request_digest(batch.batch_id, cursor, request_id),
            "ledger_action": decision["ledger_action"],
            "selected_count": len(page.selected),
            "selected": [dict(item) for item in page.selected],
            "withdrawn": [dict(item) for item in page.withdrawn],
            "next_cursor": page.next_cursor.encode() if page.next_cursor else None,
            "has_more": page.has_more,
            "start_index": page.start_index,
            "next_index": page.next_index,
            "remaining_available": page.remaining_available,
            "batch_snapshot_ids": [str(e.get("ticket_id", "")) for e in batch.snapshot_entries],
            "fresh_refund_candidates": fresh,
            "decision": decision,
        }
        self.ledger.record_page_request(
            batch_id=batch.batch_id,
            page_no=cursor.page_no,
            request_id=request_id,
            request_digest=receipt["request_digest"],
            receipt=receipt,
        )
        return receipt

    def _fresh_refund_candidates(self, batch: BatchLedgerEntry) -> list[dict[str, object]]:
        """Refunded seats accepted after this batch was opened and absent from it."""
        refunds = self.ledger.fetch_accepted_refunds(since_utc_iso=batch.created_at)
        in_snapshot = {str(e.get("ticket_id", "")) for e in batch.snapshot_entries}
        fresh = [
            {
                "ticket_id": str(r.get("ticket_id", "")),
                "performance_id": str(r.get("performance_id", "")),
                "refunded_at_utc_iso": str(r.get("refunded_at_utc_iso", "")),
            }
            for r in refunds
            if str(r.get("ticket_id", "")) not in in_snapshot
        ]
        return sorted(fresh, key=lambda r: (r["refunded_at_utc_iso"], r["ticket_id"]))

    def _decide_page_mode(
        self,
        batch: BatchLedgerEntry,
        *,
        page: object,
        next_unread: tuple[int, Mapping[str, object]] | None,
        fresh_refunds: Sequence[Mapping[str, object]],
        reference_iso: str,
        withdraw_reason,
    ) -> dict[str, object]:
        """Choose: keep serving this batch, or direct the front desk to a new one.

        A returned seat that ranks ahead of still-unread seats cannot be
        injected into this snapshot without shifting it, which would make the
        front desk's existing cursor skip seats.  So when that happens we direct
        a new batch (the returned seats get recommended promptly); otherwise we
        keep paging this batch and let the refunds surface in a follow-up batch.
        """
        next_unread_entry = next_unread[1] if next_unread else None
        if not fresh_refunds:
            if page.has_more:
                return describe_decision(
                    mode="CONTINUE_BATCH",
                    basis_code="SNAPSHOT_STABLE",
                    reasons=[
                        f"batch snapshot unchanged; {page.remaining_available} unread seat(s) remain at index {page.next_index}",
                        "no returned ticket outside this batch's snapshot",
                    ],
                    next_unread=next_unread_entry,
                    fresh_candidates=(),
                    ledger_action="PAGE_APPENDED_TO_BATCH",
                )
            return describe_decision(
                mode="BATCH_EXHAUSTED",
                basis_code="NO_UNREAD_SEATS",
                reasons=["all seats in this batch snapshot were emitted or withdrawn", "no fresh refunds"],
                next_unread=None,
                fresh_candidates=(),
                ledger_action="PAGE_RETURNED_EMPTY",
            )

        ahead = self._fresh_rank_ahead_of(batch, fresh_refunds, next_unread_entry, reference_iso)
        if page.has_more and (ahead is None or ahead):
            reasons = [
                f"{len(fresh_refunds)} returned seat(s) not in this batch's snapshot "
                + (
                    f"rank ahead of unread seat '{next_unread_entry.get('ticket_id')}'"
                    if next_unread_entry
                    else "became available while unread seats remain"
                ),
                "injecting them into this snapshot would shift order and make the current cursor skip unread seats",
                "new batch re-ranks from the live pool so returned seats are recommended right away",
            ]
            return describe_decision(
                mode="OPEN_NEW_BATCH",
                basis_code="REFUND_RANKS_AHEAD_OF_UNREAD",
                reasons=reasons,
                next_unread=next_unread_entry,
                fresh_candidates=fresh_refunds,
                ledger_action="NO_LEDGER_CHANGE_FOR_EXISTING_BATCH",
            )

        if ahead is False and next_unread_entry is not None:
            return describe_decision(
                mode="CONTINUE_BATCH",
                basis_code="REFUND_RANKS_BEHIND_UNREAD",
                reasons=[
                    f"{len(fresh_refunds)} returned seat(s) not in this batch rank behind unread seat "
                    f"'{next_unread_entry.get('ticket_id')}'",
                    "continuing this batch skips no seats; returned seats will lead the follow-up batch",
                ],
                next_unread=next_unread_entry,
                fresh_candidates=fresh_refunds,
                ledger_action="PAGE_APPENDED_TO_BATCH",
            )

        return describe_decision(
            mode="OPEN_NEW_BATCH",
            basis_code="BATCH_EXHAUSTED_WITH_REFUNDS",
            reasons=[
                f"{len(fresh_refunds)} returned seat(s) became available after this batch's unread seats ran out",
                "a fresh batch is needed to recommend them",
            ],
            next_unread=None,
            fresh_candidates=fresh_refunds,
            ledger_action="NEW_BATCH_REQUIRED",
        )

    def _fresh_rank_ahead_of(
        self,
        batch: BatchLedgerEntry,
        fresh_refunds: Sequence[Mapping[str, object]],
        next_unread_entry: Mapping[str, object] | None,
        reference_iso: str,
    ) -> bool | None:
        """Whether any fresh refund ranks ahead of the next unread seat.

        Recomputes the live order with the same policy; returns ``None`` when
        the comparison cannot be made confidently.
        """
        if next_unread_entry is None:
            return None
        _, _, stored = self.store.fetch_ticket_pool_doc()
        packer = self._build_packer()
        try:
            _ingest, ordered_live, _ood, _reg = self._score_pool(
                self._status_aware_tickets(stored), ref_time=reference_iso, packer=packer
            )
        except Exception:
            return None
        live_positions = {item.seat.ticket_id: pos for pos, item in enumerate(ordered_live)}
        target = str(next_unread_entry.get("ticket_id", ""))
        target_pos = live_positions.get(target)
        if target_pos is None:
            return None
        fresh_positions = [live_positions.get(str(r.get("ticket_id", ""))) for r in fresh_refunds]
        fresh_positions = [pos for pos in fresh_positions if pos is not None]
        if not fresh_positions:
            return None
        return min(fresh_positions) < target_pos

    # ---------------------------------------------------------------- refunds
    def apply_refunds(
        self,
        refunds: Sequence[Mapping[str, object]],
        *,
        processing_reference_iso: str | None = None,
        update_pool: bool = True,
    ) -> dict[str, object]:
        """Validate late refunds; only accepted seats may re-enter the pool."""
        self._ensure_ready()
        established = self._established_curtains()
        cancelled = {
            pid
            for pid, status in self.store.fetch_performance_statuses().items()
            if str(status).upper() == PerformanceStatus.CANCELLED.value
        }
        seen: set[tuple[str, str]] = set()
        validations: list[RefundValidation] = []
        accepted_rows: list[dict[str, object]] = []
        for raw in refunds:
            ticket_id = str(raw.get("ticket_id", "")).strip()
            performance_id = str(raw.get("performance_id", "")).strip()
            curtain = established.get(performance_id)
            if curtain is None:
                validations.append(
                    RefundValidation(
                        ticket_id=ticket_id,
                        performance_id=performance_id,
                        refunded_at_utc_iso=str(raw.get("refunded_at", "")),
                        verdict=RefundVerdict.REJECTED_INVALID_TICKET,
                        detail=f"Unknown performance '{performance_id}'; cannot verify curtain time",
                    )
                )
                continue
            verdict = validate_refund_record(
                raw,
                established_curtain_utc_iso=curtain,
                cancelled_performance_ids=frozenset(cancelled),
                seen_refund_keys=seen,
                processing_reference_iso=processing_reference_iso,
            )
            self.ledger.record_refund_event(
                ticket_id=verdict.ticket_id,
                performance_id=verdict.performance_id,
                refunded_at_utc_iso=verdict.refunded_at_utc_iso,
                verdict=verdict.verdict.value,
                accepted=verdict.accepted,
            )
            validations.append(verdict)
            if verdict.accepted and verdict.seat is not None:
                accepted_rows.append(dict(raw, ticket_origin="REFUND"))

        added = self.store.append_pool_tickets(accepted_rows) if (update_pool and accepted_rows) else 0
        return {
            "accepted_count": sum(1 for v in validations if v.accepted),
            "rejected_count": sum(1 for v in validations if not v.accepted),
            "pool_inserted_count": added,
            "verdicts": [v.as_record() for v in validations],
        }

    def _established_curtains(self) -> dict[str, str]:
        _, _, stored = self.store.fetch_ticket_pool_doc()
        curtains: dict[str, str] = {}
        for row in stored:
            pid = str(row.get("performance_id", "")).strip()
            raw_curtain = str(row.get("curtain_time", "")).strip()
            if not pid or not raw_curtain:
                continue
            try:
                curtains[pid] = parse_utc_timestamp(raw_curtain).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                continue
        return curtains

    # ------------------------------------------------------------ ops surface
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
