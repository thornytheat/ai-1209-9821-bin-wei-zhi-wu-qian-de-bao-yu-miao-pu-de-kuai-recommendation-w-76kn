"""Command-line interface for demo diagnostics, benchmarks, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import time
import tracemalloc
from typing import Sequence

from endemic_nursery_rank.http_api import create_http_server
from endemic_nursery_rank.nursery_parity import NurseryParityService
from endemic_nursery_rank.pipeline import NurseryRankPipeline
from endemic_nursery_rank.plot_taxon_intake import PlotCandidate


def _default_sample_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "sample_data" / "montane_flora_plots.json"


def _load_sample_dataset(path: Path) -> tuple[int, list[PlotCandidate]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cutoff_ts = int(raw["season_cutoff_ts"])
    plots = [PlotCandidate.from_mapping(row) for row in raw["plots"]]
    return cutoff_ts, plots


def run_demo(sample_path: Path | None = None) -> dict[str, object]:
    """Execute end-to-end sample nursery commit and return structured diagnostics."""
    resolved = _default_sample_path() if sample_path is None else sample_path
    cutoff_ts, plots = _load_sample_dataset(resolved)
    pipeline = NurseryRankPipeline(":memory:")
    try:
        commit_res = pipeline.submit_batch(
            commit_key="demo_montane_spring",
            candidates=plots,
            season_cutoff_ts=cutoff_ts,
            micro_batch_size=3,
        )
        snapshot = pipeline.get_epochs_snapshot()
        return {
            "command": "demo",
            "dataset": resolved.name,
            "commit_result": commit_res,
            "active_epoch": snapshot["active_epoch"],
            "active_holds": snapshot["active_holds"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 4) -> dict[str, object]:
    """Benchmark micro-batch nursery ingestion latency, throughput, and peak memory."""
    if items < 4 or batches < 1:
        raise ValueError("items must be >= 4 and batches >= 1")
    parity = NurseryParityService()
    plots = parity.generate_synthetic_plots(items)
    chunk_size = max(1, (len(plots) + batches - 1) // batches)
    latencies_ms: list[float] = []

    pipeline = NurseryRankPipeline(":memory:")
    tracemalloc.start()
    start_total = time.perf_counter()
    try:
        for idx in range(batches):
            chunk = plots[idx * chunk_size : (idx + 1) * chunk_size]
            if not chunk:
                continue
            t0 = time.perf_counter()
            pipeline.submit_batch(
                commit_key=f"bench_batch_{idx}",
                candidates=chunk,
                season_cutoff_ts=1767225600,
                micro_batch_size=max(1, len(chunk) // 4),
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_sec = max(time.perf_counter() - start_total, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        pipeline.close()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    return {
        "command": "bench",
        "items": items,
        "batches": len(latencies_ms),
        "elapsed_ms": round(elapsed_sec * 1000.0, 3),
        "throughput_items_per_sec": round(items / elapsed_sec, 2),
        "p95_ms": round(sorted_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_retract_bench(
    items: int = 10000,
    batches: int = 10,
    db_path: str | None = None,
) -> dict[str, object]:
    """Build an N-plot ledger, restart from the file DB, and time one durable retraction."""
    if items < 4 or batches < 1:
        raise ValueError("items must be >= 4 and batches >= 1")
    parity = NurseryParityService()
    plots = parity.generate_synthetic_plots(items)
    cutoff_ts = 1767225600

    own_tmp: tempfile.TemporaryDirectory[str] | None = None
    resolved_db = db_path
    if resolved_db is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="nursery_retract_bench_")
        resolved_db = str(Path(own_tmp.name) / "retract_bench.sqlite3")

    try:
        setup = NurseryRankPipeline(resolved_db)
        chunk_size = max(1, (len(plots) + batches - 1) // batches)
        active_ver = 1
        try:
            for idx in range(batches):
                chunk = plots[idx * chunk_size : (idx + 1) * chunk_size]
                if not chunk:
                    continue
                committed = setup.submit_batch(
                    commit_key=f"retbench_batch_{idx:02d}",
                    candidates=chunk,
                    season_cutoff_ts=cutoff_ts,
                    expected_policy_version=active_ver,
                    micro_batch_size=4,
                )
                active_ver = committed["policy_version"]
            late_batch = [
                PlotCandidate(
                    "RETBENCH-LATE-001", "TAXUS_YUNNANENSIS", "cangshan_east", "shard_retbench_frost",
                    cutoff_ts - 10, 6.3, 1320.0, 0.66, 0.78, -42.0, 1.2,
                ),
                PlotCandidate(
                    "RETBENCH-LATE-002", "TAXUS_YUNNANENSIS", "cangshan_east", "shard_retbench_frost",
                    cutoff_ts - 9, 6.31, 1321.0, 0.67, 0.79, -41.0, 1.1,
                ),
            ]
            late = setup.submit_batch(
                commit_key="retbench_late",
                candidates=late_batch,
                season_cutoff_ts=cutoff_ts,
                expected_policy_version=active_ver,
                micro_batch_size=2,
            )
            active_ver = late["policy_version"]
        finally:
            setup.close()

        # Simulate a service restart: a brand-new pipeline opens the same durable ledger.
        pipeline = NurseryRankPipeline(resolved_db)
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            retract_res = pipeline.retract_batch(
                commit_key="retbench_late", expected_policy_version=active_ver
            )
            retract_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            t0 = time.perf_counter()
            retry_res = pipeline.retract_batch("retbench_late")
            retry_ms = (time.perf_counter() - t0) * 1000.0
            epoch_count = len(pipeline.get_epochs_snapshot()["epochs"])
        finally:
            pipeline.close()
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()

    sla_time_ok = retract_ms < 3000.0
    sla_memory_ok = peak_bytes < 64 * 1024 * 1024
    return {
        "command": "retract-bench",
        "items": items,
        "batches": batches,
        "db_path": resolved_db,
        "retract_ms": round(retract_ms, 2),
        "retract_under_3s": sla_time_ok,
        "peak_trace_memory_mib": round(peak_bytes / (1024.0 * 1024.0), 2),
        "peak_memory_under_64mib": sla_memory_ok,
        "sla_passed": sla_time_ok and sla_memory_ok,
        "idempotent_retry_ms": round(retry_ms, 3),
        "retry_idempotent": bool(retry_res["idempotent_replay"]),
        "retraction_epoch_id": retract_res["epoch_id"],
        "retraction_policy_version": retract_res["policy_version"],
        "remaining_plots": retract_res["remaining_plots"],
        "epoch_count_after_retry": epoch_count,
        "retry_same_epoch": retry_res["epoch_id"] == retract_res["epoch_id"],
    }


def run_fault_replay(sample_path: Path | None = None) -> dict[str, object]:
    """Run full cross-topology parity, stale-policy fencing, rollback, and retraction replay."""
    resolved = _default_sample_path() if sample_path is None else sample_path
    cutoff_ts, plots = _load_sample_dataset(resolved)
    parity = NurseryParityService()
    report = parity.run_fault_replay(plots, season_cutoff_ts=cutoff_ts)
    return {
        "command": "fault-replay",
        "dataset": resolved.name,
        "report": asdict(report),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="endemic_nursery_rank",
        description="Endangered flora conservation nursery micro-shard aggregation & rank engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run sample nursery dataset diagnostics")
    demo_p.add_argument("--dataset", type=Path, default=None, help="Optional JSON dataset path")

    bench_p = sub.add_parser("bench", help="Measure throughput, p95 latency, and peak memory")
    bench_p.add_argument("--items", type=int, default=400, help="Number of synthetic nursery plots")
    bench_p.add_argument("--batches", type=int, default=4, help="Number of sequential commits")

    fault_p = sub.add_parser("fault-replay", help="Verify topology parity and rollback fault isolation")
    fault_p.add_argument("--dataset", type=Path, default=None, help="Optional JSON dataset path")

    retract_bench_p = sub.add_parser(
        "retract-bench",
        help="Benchmark durable retraction of a 10k-plot ledger against 3s / 64MiB SLA",
    )
    retract_bench_p.add_argument("--items", type=int, default=10000, help="Number of synthetic nursery plots")
    retract_bench_p.add_argument("--batches", type=int, default=10, help="Number of valid sequential commits")
    retract_bench_p.add_argument("--db-path", default=None, help="Reuse a SQLite ledger path (default: temp DB)")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("NURSERY_DB_PATH", ":memory:"),
        help="SQLite database file path or :memory:",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(args.dataset), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items, args.batches), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "fault-replay":
        result = run_fault_replay(args.dataset)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["report"]["all_passed"] else 1
    if args.command == "retract-bench":
        result = run_retract_bench(items=args.items, batches=args.batches, db_path=args.db_path)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["sla_passed"] and result["retry_same_epoch"] else 1
    if args.command == "serve":
        pipeline = NurseryRankPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
