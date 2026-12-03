from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from concert_seat_rerank.boxoffice_trace import BoxOfficeTraceLedger, verify_trace_export
from concert_seat_rerank.quota_conservation import allocate_decimal_budget, allocate_integer_quota
from concert_seat_rerank.seat_bias_estimator import PropensityRegistry
from concert_seat_rerank.tier_diversity_packer import PackStatus, RerankOutcome


def _dummy_rerank(bias_version: int) -> RerankOutcome:
    return RerankOutcome(
        status=PackStatus.OK,
        policy_digest="pol-digest-01",
        bias_model_version=bias_version,
        ood_rejected_ids=("TKT-DIRTY-OOD",),
        deferred_by_diversity_ids=(),
        tier_distribution={"ORCHESTRA_A": 2, "MEZZANINE_B": 2},
        floor_distribution={"F1_STALLS": 2, "F2_DRESS": 2},
        ranked_seats=(),
    )


class TestBoxOfficeTrace(unittest.TestCase):
    def test_sqlite_wal_journal_mode_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            self.assertEqual(ledger.current_journal_mode(), "wal")

    def test_append_and_fetch_run_binds_bias_version_and_pool_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            reg = PropensityRegistry(model_version=5, slot_propensities={1: 1.0, 2: 0.64})
            snap = reg.snapshot()
            ledger.archive_bias_snapshot(snap)

            budget = allocate_decimal_budget("1000.00", {"ORCHESTRA_A": "1", "MEZZANINE_B": "1", "BALCONY_C": "1"})
            quota = allocate_integer_quota(10, {"ORCHESTRA_A": "1", "MEZZANINE_B": "1", "BALCONY_C": "1"})
            entry = ledger.append_rerank_run(
                reference_utc_iso="2026-12-03T10:00:00Z",
                pool_digest="pool-sha-123",
                bias_snapshot=snap,
                rerank_outcome=_dummy_rerank(5),
                budget_plan=budget,
                quota_plan=quota,
                quarantined_count=1,
            )
            loaded = ledger.fetch_run(entry.run_id)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["bias_model_version"], 5)
            self.assertEqual(loaded["pool_digest"], "pool-sha-123")
            self.assertTrue(loaded["budget_conserved"])
            self.assertTrue(loaded["quota_conserved"])

    def test_atomic_json_export_passes_sha256_seal_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            reg = PropensityRegistry(model_version=7, slot_propensities={1: 1.0})
            snap = reg.snapshot()
            ledger.archive_bias_snapshot(snap)
            budget = allocate_decimal_budget("100.00", {"A": "1", "B": "1", "C": "1"})
            quota = allocate_integer_quota(6, {"A": "1", "B": "1", "C": "1"})
            ledger.append_rerank_run(
                reference_utc_iso="2026-12-03T10:00:00Z",
                pool_digest="pool-7",
                bias_snapshot=snap,
                rerank_outcome=_dummy_rerank(7),
                budget_plan=budget,
                quota_plan=quota,
                quarantined_count=0,
            )
            out_file = Path(tmpdir) / "exports" / "boxoffice_trace.json"
            receipt = ledger.dump_atomic_json(out_file)
            self.assertTrue(out_file.exists())
            self.assertEqual(receipt.run_count, 1)
            self.assertEqual(receipt.latest_bias_version, 7)
            valid, reason = verify_trace_export(out_file)
            self.assertTrue(valid)
            self.assertEqual(reason, "SEAL_VALID")

    def test_tampered_export_detected_by_seal_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            out_file = Path(tmpdir) / "trace.json"
            ledger.dump_atomic_json(out_file)
            doc = json.loads(out_file.read_text(encoding="utf-8"))
            doc["ledger_body"]["latest_bias_version"] = 999
            out_file.write_text(json.dumps(doc), encoding="utf-8")

            valid, reason = verify_trace_export(out_file)
            self.assertFalse(valid)
            self.assertEqual(reason, "SEAL_VERIFICATION_FAILED")

    def test_overview_counts_runs_and_bias_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            reg = PropensityRegistry(model_version=5)
            snap = reg.snapshot()
            ledger.archive_bias_snapshot(snap)
            budget = allocate_decimal_budget("100.00", {"A": "1"})
            quota = allocate_integer_quota(2, {"A": "1"})
            for idx in range(3):
                ledger.append_rerank_run(
                    reference_utc_iso="2026-12-03T10:00:00Z",
                    pool_digest=f"p-{idx}",
                    bias_snapshot=snap,
                    rerank_outcome=_dummy_rerank(5),
                    budget_plan=budget,
                    quota_plan=quota,
                    quarantined_count=0,
                )
            ov = ledger.overview()
            self.assertEqual(ov.journal_mode, "wal")
            self.assertEqual(ov.total_runs, 3)
            self.assertEqual(ov.total_bias_snapshots, 1)
            self.assertEqual(len(ov.recent_run_ids), 3)

    def test_missing_run_and_missing_export_handled_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = BoxOfficeTraceLedger(Path(tmpdir) / "trace.db")
            self.assertIsNone(ledger.fetch_run("BOX-UNKNOWN"))
            valid, reason = verify_trace_export(Path(tmpdir) / "missing.json")
            self.assertFalse(valid)
            self.assertEqual(reason, "EXPORT_FILE_MISSING")


if __name__ == "__main__":
    unittest.main()
