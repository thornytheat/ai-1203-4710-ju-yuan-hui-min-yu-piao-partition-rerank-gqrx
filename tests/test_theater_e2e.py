from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from concert_seat_rerank.cli_runner import main as cli_main
from concert_seat_rerank.http_gateway import create_boxoffice_server
from concert_seat_rerank.ranker_app import ConcertRerankApp, RuntimeConfigPaths

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "sample_data"
CFG_DIR = PROJECT_ROOT / "configs"


class TestTheaterEndToEnd(unittest.TestCase):
    def _paths(self, tmpdir: str) -> RuntimeConfigPaths:
        return RuntimeConfigPaths(
            db_path=Path(tmpdir) / "boxoffice_e2e.db",
            data_dir=DATA_DIR,
            config_dir=CFG_DIR,
        )

    def test_full_rerank_pipeline_unifies_timezones_blocks_ood_and_conserves_quotas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = ConcertRerankApp(self._paths(tmpdir))
            app.initialize_pool(overwrite=True)
            out = app.run_rerank(top_k=8)

            self.assertEqual(out["ingest"]["quarantined_count"], 1)
            self.assertEqual(out["rerank"]["status"], "OK")
            self.assertIn("TKT-DIRTY-OOD", out["rerank"]["ood_rejected_ids"])
            self.assertTrue(out["budget_allocation"]["conserved"])
            self.assertTrue(out["quota_allocation"]["conserved"])
            self.assertEqual(out["budget_allocation"]["allocated_total"], "1000.00")
            self.assertLess(out["calibration"]["ece_after"], out["calibration"]["ece_before"])
            # Mixed Z and +08:00 for 11:30Z Mahler concert landed in one UTC bucket
            self.assertEqual(out["ingest"]["bucket_counts"]["2026-12-03T11:30Z"], 7)

    def test_propensity_version_bump_reflected_in_subsequent_rerank_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = ConcertRerankApp(self._paths(tmpdir))
            app.initialize_pool(overwrite=True)
            published = app.publish_propensity(
                expected_version=5,
                slot_updates={9: 0.15},
                updated_by="ops_chief",
            )
            self.assertEqual(published["model_version"], 6)

            out = app.run_rerank(top_k=6)
            self.assertEqual(out["bias_model"]["model_version"], 6)
            fetched = app.ledger.fetch_run(out["run_id"])
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched["bias_model_version"], 6)

    def test_cli_load_rerank_check_traps_and_dump_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli.db")
            export_path = str(Path(tmpdir) / "trace.json")
            base = ["--db", db_path, "--data-dir", str(DATA_DIR), "--config-dir", str(CFG_DIR)]

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = cli_main(base + ["load-pool"])
            self.assertEqual(rc1, 0)
            self.assertEqual(json.loads(buf.getvalue())["pool"]["journal_mode"], "wal")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc2 = cli_main(base + ["rerank", "--top-k", "6"])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc3 = cli_main(base + ["check-traps"])
            self.assertEqual(rc3, 0)
            self.assertTrue(json.loads(buf.getvalue())["all_passed"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc4 = cli_main(base + ["dump-ledger", "--out", export_path])
            self.assertEqual(rc4, 0)
            self.assertTrue(json.loads(buf.getvalue())["export"]["seal_verified"])

    def test_cli_publish_bias_stale_version_returns_conflict_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli_bias.db")
            base = ["--db", db_path, "--data-dir", str(DATA_DIR), "--config-dir", str(CFG_DIR)]
            with redirect_stdout(io.StringIO()):
                cli_main(base + ["load-pool"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    base + ["publish-bias", "--expected-version", "2", "--slot", "5", "--propensity", "0.30"]
                )
            self.assertEqual(rc, 3)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error_code"], "BIAS_VERSION_CONFLICT")

    def test_http_gateway_healthz_rerank_and_409_optimistic_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            server = create_boxoffice_server("127.0.0.1", 0, paths=self._paths(tmpdir))
            port = server.server_address[1]
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{url}/healthz", timeout=5) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["journal_mode"], "wal")

                rerank_req = urllib.request.Request(
                    f"{url}/api/v1/rerank",
                    data=json.dumps({"top_k": 6}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(rerank_req, timeout=5) as resp:
                    rr = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rr["ok"])
                self.assertEqual(rr["rerank"]["status"], "OK")

                stale_req = urllib.request.Request(
                    f"{url}/api/v1/propensity/publish",
                    data=json.dumps({"expected_version": 1, "slot_updates": {"1": 0.98}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_ctx:
                    urllib.request.urlopen(stale_req, timeout=5)
                self.assertEqual(http_ctx.exception.code, 409)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
