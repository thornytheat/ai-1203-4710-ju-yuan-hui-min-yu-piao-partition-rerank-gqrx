from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from concert_seat_rerank.http_gateway import create_boxoffice_server
from concert_seat_rerank.ranker_app import ConcertRerankApp, RuntimeConfigPaths
from concert_seat_rerank.seat_bias_estimator import StaleBiasVersionError


def _print_json(data: dict[str, object]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="concert-rerank",
        description="Municipal theater near-curtain benefit ticket reranking CLI",
    )
    parser.add_argument("--db", dest="db_path", default=None, help="SQLite WAL state database path")
    parser.add_argument("--data-dir", dest="data_dir", default=None, help="Sample data directory")
    parser.add_argument("--config-dir", dest="config_dir", default=None, help="Config directory")

    sub = parser.add_subparsers(dest="action", required=True)

    p_load = sub.add_parser("load-pool", help="Initialize showtime pool and propensity model into SQLite WAL")
    p_load.add_argument("--overwrite", action="store_true", help="Reset existing database rows")

    p_rank = sub.add_parser("rerank", help="Run near-curtain reranking, diversity packing, and quota conservation")
    p_rank.add_argument("--tickets-file", default=None, help="Optional custom JSON file with showtime tickets")
    p_rank.add_argument("--reference-iso", default=None, help="Optional UTC/offset reference timestamp")
    p_rank.add_argument("--top-k", type=int, default=8, help="Maximum seats in ranked recommendation list")

    p_bias = sub.add_parser("publish-bias", help="Update position propensity model with optimistic locking")
    p_bias.add_argument("--expected-version", type=int, required=True, help="Expected propensity model version")
    p_bias.add_argument("--slot", type=int, required=True, help="Exposure slot index (>=1)")
    p_bias.add_argument("--propensity", type=float, required=True, help="Updated slot propensity in (0, 1]")
    p_bias.add_argument("--operator", default="cli_ops", help="Operator identity")

    sub.add_parser("check-traps", help="Execute built-in dirty-data and trap resilience verification")

    p_dump = sub.add_parser("dump-ledger", help="Inspect WAL ledger overview and write atomic JSON export")
    p_dump.add_argument("--out", required=True, help="Output file path for atomic sealed JSON export")

    p_srv = sub.add_parser("serve", help="Run standard-library HTTP API gateway")
    p_srv.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    paths = RuntimeConfigPaths.from_env(
        db_path=args.db_path,
        data_dir=args.data_dir,
        config_dir=args.config_dir,
    )
    app = ConcertRerankApp(paths)

    if args.action == "load-pool":
        state = app.initialize_pool(overwrite=args.overwrite)
        _print_json({"ok": True, "pool": state})
        return 0

    if args.action == "rerank":
        raw_tickets = None
        ref_iso = args.reference_iso
        if args.tickets_file:
            doc = json.loads(Path(args.tickets_file).read_text(encoding="utf-8"))
            raw_tickets = doc.get("tickets", [])
            ref_iso = ref_iso or doc.get("snapshot_utc")
        result = app.run_rerank(raw_tickets=raw_tickets, reference_iso=ref_iso, top_k=args.top_k)
        _print_json({"ok": True, **result})
        return 0

    if args.action == "publish-bias":
        try:
            snap = app.publish_propensity(
                expected_version=args.expected_version,
                slot_updates={args.slot: args.propensity},
                updated_by=args.operator,
            )
            _print_json({"ok": True, "bias_model": snap})
            return 0
        except StaleBiasVersionError as exc:
            _print_json({"ok": False, **exc.serialize()})
            return 3

    if args.action == "check-traps":
        report = app.verify_all_traps()
        _print_json({"ok": bool(report["all_passed"]), **report})
        return 0 if report["all_passed"] else 4

    if args.action == "dump-ledger":
        export_info = app.export_ledger_snapshot(args.out)
        overview = app.ledger.overview().as_record()
        _print_json({"ok": bool(export_info["seal_verified"]), "overview": overview, "export": export_info})
        return 0 if export_info["seal_verified"] else 5

    if args.action == "serve":
        server = create_boxoffice_server(args.host, args.port, paths=paths)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
