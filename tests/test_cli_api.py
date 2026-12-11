"""Unit tests for CLI commands and pure-stdlib HTTP API dispatch + ephemeral-port smoke test."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from bamboo_paper_rank.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from bamboo_paper_rank.folio_probe import generate_conservation_dataset
from bamboo_paper_rank.http_api import BambooPaperHttpApp, create_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_and_bench_and_fault_replay(self) -> None:
        demo_out = run_demo_command(seed=202611, top_k=3)
        self.assertEqual(demo_out["status"], "COMMITTED")
        self.assertIn("top_rankings", demo_out)

        bench_out = run_bench_command(items=200, batches=10, seed=202611)
        self.assertTrue(bench_out["report"]["passed"])  # type: ignore[index]

        fault_out = run_fault_replay_command(seed=202611)
        self.assertTrue(fault_out["passed"])
        self.assertTrue(fault_out["missing_weights"]["passed"])  # type: ignore[index]
        self.assertTrue(fault_out["rollback_isolation"]["stale_checkpoint_rejected"])  # type: ignore[index]

    def test_http_dispatch_healthz_routes_and_profiles(self) -> None:
        app = BambooPaperHttpApp()
        try:
            st_h, body_h = app.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {item["path"] for item in body_r["routes"]}
            self.assertIn("/api/paper/rank", paths)
            self.assertIn("/api/paper/rollback", paths)

            st_p, body_p = app.dispatch("GET", "/api/paper/profiles")
            self.assertEqual(st_p, 200)
            self.assertEqual(body_p["active_profile"]["profile_version"], 1)
        finally:
            app.close()

    def test_http_dispatch_rank_idempotent_and_audit(self) -> None:
        app = BambooPaperHttpApp()
        try:
            cands, cutoff = generate_conservation_dataset(num_queries=2, lots_per_query=4, seed=71)
            payload = {
                "batch_id": "http-b1",
                "commit_key": "http-ck1",
                "cutoff_ts": cutoff,
                "expected_revision": 1,
                "apply_update": True,
                "top_k": 3,
                "candidates": [c.to_dict() for c in cands],
            }
            st1, b1 = app.dispatch("POST", "/api/paper/rank", payload)
            st2, b2 = app.dispatch("POST", "/api/paper/rank", payload)
            self.assertEqual(st1, 200)
            self.assertEqual(b1["status"], "COMMITTED")
            self.assertEqual(st2, 200)
            self.assertEqual(b2["status"], "REPLAYED")
            self.assertTrue(b2["was_replayed"])

            st_a, body_a = app.dispatch("GET", "/api/paper/audit?limit=10")
            self.assertEqual(st_a, 200)
            self.assertEqual(body_a["commit_count"], 1)
            self.assertGreaterEqual(body_a["quarantined_count"], 1)
        finally:
            app.close()

    def test_http_dispatch_rollback_and_conflict(self) -> None:
        app = BambooPaperHttpApp()
        try:
            app.db.publish_profile_version(
                feature_means=(1.5, 27.0, 25.0, 2.2, 7.8, 3.0),
                feature_scales=(0.35, 5.0, 6.0, 0.45, 0.55, 2.2),
                expected_revision=1,
            )
            st_conflict, body_c = app.dispatch(
                "POST",
                "/api/paper/rank",
                {
                    "batch_id": "stale-b",
                    "commit_key": "stale-ck",
                    "expected_revision": 1,
                    "candidates": [],
                },
            )
            self.assertEqual(st_conflict, 409)
            self.assertEqual(body_c["error"], "optimistic_lock_conflict")

            st_rb, body_rb = app.dispatch(
                "POST",
                "/api/paper/rollback",
                {"target_profile_version": 1, "reason": "revert v2"},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(body_rb["active_profile_version"], 1)
            self.assertIsNotNone(body_rb["rollback_id"])

            st_a, body_a = app.dispatch("GET", "/api/paper/audit?limit=5")
            self.assertEqual(st_a, 200)
            self.assertEqual(body_a["rollback_count"], 1)
            self.assertEqual(body_a["rollback_events"][0]["reason"], "revert v2")
        finally:
            app.close()

    def test_http_dispatch_validation_and_not_found_errors(self) -> None:
        app = BambooPaperHttpApp()
        try:
            st_bad, _ = app.dispatch("POST", "/api/paper/rank", {"candidates": "not-a-list"})
            self.assertEqual(st_bad, 400)
            st_miss, _ = app.dispatch("GET", "/api/paper/unknown")
            self.assertEqual(st_miss, 404)
            st_rb_miss, _ = app.dispatch("POST", "/api/paper/rollback", {"target_profile_version": 99})
            self.assertEqual(st_rb_miss, 404)
        finally:
            app.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
