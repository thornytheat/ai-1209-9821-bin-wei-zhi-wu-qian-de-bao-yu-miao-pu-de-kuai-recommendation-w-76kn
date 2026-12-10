"""Integration tests for HTTP API routes, ephemeral server smoke, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import unittest
from urllib.request import urlopen

from endemic_nursery_rank.cli import run_bench, run_demo, run_fault_replay
from endemic_nursery_rank.http_api import NurseryHttpApp, create_http_server
from endemic_nursery_rank.pipeline import NurseryRankPipeline


def _sample_payload(commit_key: str, expected_version: int = 1) -> bytes:
    root = Path(__file__).resolve().parents[1]
    raw = json.loads((root / "sample_data" / "montane_flora_plots.json").read_text(encoding="utf-8"))
    body = {
        "commit_key": commit_key,
        "season_cutoff_ts": raw["season_cutoff_ts"],
        "expected_policy_version": expected_version,
        "micro_batch_size": 3,
        "plots": raw["plots"],
    }
    return json.dumps(body).encode("utf-8")


class TestApiAndCli(unittest.TestCase):
    def test_healthz_and_routes_dispatch(self) -> None:
        pipe = NurseryRankPipeline(":memory:")
        app = NurseryHttpApp(pipe)
        try:
            st_h, health = app.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["policy_version"], 1)

            st_r, routes = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/nursery/commit", paths)
            self.assertIn("/api/v1/nursery/epochs", paths)
            self.assertIn("/api/v1/nursery/rollback", paths)
            self.assertIn("/api/v1/nursery/retract", paths)
        finally:
            pipe.close()

    def test_commit_epochs_rollback_and_stale_conflict_via_http_dispatch(self) -> None:
        pipe = NurseryRankPipeline(":memory:")
        app = NurseryHttpApp(pipe)
        try:
            st1, res1 = app.dispatch("POST", "/api/v1/nursery/commit", _sample_payload("http_c1", 1))
            self.assertEqual(st1, 200)
            self.assertEqual(res1["policy_version"], 2)
            self.assertEqual(res1["accepted_count"], 8)
            self.assertEqual(res1["rejected_future_ids"], ["PLT-FUT-999"])
            self.assertEqual(res1["masked_inactive_ids"], ["PLT-PAD-901"])

            st_ep, epochs = app.dispatch("GET", "/api/v1/nursery/epochs")
            self.assertEqual(st_ep, 200)
            self.assertEqual(len(epochs["epochs"]), 2)

            st_rb, rb = app.dispatch(
                "POST",
                "/api/v1/nursery/rollback",
                json.dumps({"target_epoch_id": 1, "reason": "test_rb"}).encode("utf-8"),
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["new_policy_version"], 3)

            st_conflict, err = app.dispatch(
                "POST",
                "/api/v1/nursery/commit",
                _sample_payload("stale_after_rb", 1),
            )
            self.assertEqual(st_conflict, 409)
            self.assertIn("error", err)
        finally:
            pipe.close()

    def test_retract_route_and_bad_request_handling(self) -> None:
        pipe = NurseryRankPipeline(":memory:")
        app = NurseryHttpApp(pipe)
        try:
            st1, res1 = app.dispatch("POST", "/api/v1/nursery/commit", _sample_payload("ret_c1", 1))
            self.assertEqual(st1, 200)

            st_ret, ret = app.dispatch(
                "POST",
                "/api/v1/nursery/retract",
                json.dumps(
                    {"commit_key": "ret_c1", "expected_policy_version": res1["policy_version"]}
                ).encode("utf-8"),
            )
            self.assertEqual(st_ret, 200)
            self.assertEqual(ret["status"], "retracted")
            self.assertEqual(ret["remaining_plots"], 0)

            st_bad, _ = app.dispatch("POST", "/api/v1/nursery/commit", b"{invalid")
            self.assertEqual(st_bad, 400)

            st_nf, _ = app.dispatch("GET", "/unknown/path")
            self.assertEqual(st_nf, 404)
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipe = NurseryRankPipeline(":memory:")
        server = create_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipe.close()

    def test_cli_demo_and_bench_return_structured_metrics(self) -> None:
        demo_out = run_demo()
        self.assertEqual(demo_out["command"], "demo")
        self.assertEqual(demo_out["commit_result"]["accepted_count"], 8)

        bench_out = run_bench(items=80, batches=2)
        self.assertEqual(bench_out["command"], "bench")
        self.assertEqual(bench_out["items"], 80)
        self.assertGreater(bench_out["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(bench_out["p95_ms"], 0.0)
        self.assertGreater(bench_out["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_all_invariants(self) -> None:
        replay_out = run_fault_replay()
        self.assertEqual(replay_out["command"], "fault-replay")
        self.assertTrue(replay_out["report"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
