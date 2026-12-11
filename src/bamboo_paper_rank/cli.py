"""Command-line interface for bamboo-paper ranking demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .archive_db.service import ArchiveDbService
from .folio_probe.service import FolioProbeService, generate_conservation_dataset
from .http_api import create_server
from .paper_ranker.service import PaperRankerService
from .rank_audit.service import RankAuditService


def run_demo_command(seed: int = 202611, top_k: int = 3) -> dict[str, object]:
    """Run an end-to-end conservation bamboo-paper ranking, audit, and commit demo."""
    db = ArchiveDbService(":memory:")
    try:
        candidates, cutoff_ts = generate_conservation_dataset(
            num_queries=4,
            lots_per_query=6,
            seed=seed,
            include_padding=True,
            include_future=True,
            include_anomalies=True,
        )
        ranker = PaperRankerService(archive_db=db)
        audit = RankAuditService(archive_db=db)
        rev = db.get_current_revision()

        result = ranker.run_batch(
            batch_id="demo-batch-001",
            raw_candidates=candidates,
            cutoff_ts=cutoff_ts,
            apply_update=True,
            top_k=top_k,
        )
        commit_outcome = audit.commit_with_audit(
            result,
            commit_key="demo-commit-001",
            expected_revision=rev,
        )
        return {
            "command": "demo",
            "status": commit_outcome.commit_entry.status,
            "db_revision": commit_outcome.db_revision,
            "intake": result.intake_stats.to_dict(),
            "safety": result.safety_verdict.to_dict(),
            "reduction": result.reduction.to_dict(),
            "audit": commit_outcome.audit.to_dict(),
            "top_rankings": {
                qid: [row.to_dict() for row in rows]
                for qid, rows in result.post_rankings.items()
            },
            "quarantined_lots": [q.to_dict() for q in result.quarantined_records],
        }
    finally:
        db.close()


def run_bench_command(items: int = 600, batches: int = 30, seed: int = 202611) -> dict[str, object]:
    """Run bounded-memory streaming throughput benchmark."""
    probe = FolioProbeService()
    report = probe.run_streaming_memory_benchmark(
        total_items=items,
        total_batches=batches,
        seed=seed,
    )
    return {"command": "bench", "report": report.to_dict()}


def run_fault_replay_command(seed: int = 202611) -> dict[str, object]:
    """Run 5-mode parity fuzzer, concurrent profile-rollback replay, and missing-weights probe."""
    probe = FolioProbeService()
    parity = probe.run_five_mode_parity_probe(seed=seed)
    rollback = probe.run_rollback_isolation_probe(seed=seed)
    missing = probe.run_missing_weights_probe(seed=seed)
    passed = parity.passed and rollback.passed and missing.passed
    return {
        "command": "fault-replay",
        "passed": passed,
        "five_mode_parity": parity.to_dict(),
        "rollback_isolation": rollback.to_dict(),
        "missing_weights": missing.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bamboo_paper_rank",
        description="Deterministic micro-batch ranking engine for rare-book conservation bamboo paper.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end ranking and audit demo")
    p_demo.add_argument("--seed", type=int, default=202611)
    p_demo.add_argument("--top-k", type=int, default=3)

    p_bench = sub.add_parser("bench", help="Run streaming bounded-memory benchmark")
    p_bench.add_argument("--items", type=int, default=600)
    p_bench.add_argument("--batches", type=int, default=30)
    p_bench.add_argument("--seed", type=int, default=202611)

    p_fault = sub.add_parser("fault-replay", help="Run 5-mode parity and rollback isolation probes")
    p_fault.add_argument("--seed", type=int, default=202611)

    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=18490)
    p_serve.add_argument("--db", default=None, help="SQLite WAL path (default env or :memory:)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        output = run_demo_command(seed=args.seed, top_k=args.top_k)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "bench":
        output = run_bench_command(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["report"]["passed"] else 1  # type: ignore[index]

    if args.subcommand == "fault-replay":
        output = run_fault_replay_command(seed=args.seed)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["passed"] else 1

    if args.subcommand == "serve":
        server, app = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            actual_host, actual_port = server.server_address[:2]
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "host": actual_host,
                        "port": actual_port,
                        "db_path": app.db.db_path,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
