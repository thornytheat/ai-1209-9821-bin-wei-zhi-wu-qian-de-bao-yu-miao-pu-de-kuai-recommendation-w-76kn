"""Regression tests for late-batch retraction reconciliation.

Covers the incident acceptance criteria:

* after retraction, recommendation / weights / frost holds equal a replay of only the
  still-valid batches (including a batch retracted in the middle of the history);
* retrying the same retraction after a service restart returns the original receipt and
  creates no new epoch/version;
* concurrent plot reports linearize with the retraction: batches already persisted are
  included in the new-version recommendation;
* retracting a ten-thousand-plot ledger stays within 3 seconds and 64 MiB extra peak.
"""

from __future__ import annotations

import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path

from endemic_nursery_rank.http_api import NurseryHttpApp
from endemic_nursery_rank.nursery_parity import NurseryParityService
from endemic_nursery_rank.pipeline import NurseryRankPipeline
from endemic_nursery_rank.plot_taxon_intake import PlotCandidate

CUTOFF_TS = 1767225600


def plot(
    plot_id: str,
    shard_id: str,
    *,
    logit: float = 0.0,
    soil_ph: float = 6.0,
    chill_hours: float = 1200.0,
    canopy_ratio: float = 0.6,
    drainage_idx: float = 0.7,
    priority_weight: float = 1.0,
    taxon_code: str = "TAXON_X",
    nursery_zone: str = "zone_a",
    survey_ts: int = 1766102400,
) -> PlotCandidate:
    return PlotCandidate(
        plot_id, taxon_code, nursery_zone, shard_id, survey_ts,
        soil_ph, chill_hours, canopy_ratio, drainage_idx, logit, priority_weight,
    )


VALID_A = [
    plot("A1", "shard_a", soil_ph=5.8, chill_hours=1400.0, canopy_ratio=0.64, drainage_idx=0.81, priority_weight=1.25),
    plot("A2", "shard_a", soil_ph=6.1, chill_hours=1490.0, canopy_ratio=0.71, drainage_idx=0.77, priority_weight=1.40),
    plot("A3", "shard_b", soil_ph=6.4, chill_hours=1180.0, canopy_ratio=0.58, drainage_idx=0.69, priority_weight=1.10),
    plot("A4", "shard_b", soil_ph=6.5, chill_hours=1190.0, canopy_ratio=0.60, drainage_idx=0.70, priority_weight=1.05),
]

LATE_FROST = [
    plot("L1", "shard_frost", logit=-40.0, soil_ph=6.3, chill_hours=1320.0, canopy_ratio=0.66, drainage_idx=0.78, priority_weight=1.2),
    plot("L2", "shard_frost", logit=-38.0, soil_ph=6.35, chill_hours=1330.0, canopy_ratio=0.67, drainage_idx=0.79, priority_weight=1.1),
]

VALID_C = [
    plot("C1", "shard_c", soil_ph=5.5, chill_hours=1600.0, canopy_ratio=0.55, drainage_idx=0.60, priority_weight=1.5),
    plot("C2", "shard_c", soil_ph=5.6, chill_hours=1620.0, canopy_ratio=0.57, drainage_idx=0.62, priority_weight=1.3),
    plot("C3", "shard_d", soil_ph=6.0, chill_hours=1250.0, canopy_ratio=0.62, drainage_idx=0.72, priority_weight=1.0),
    plot("C4", "shard_d", soil_ph=6.1, chill_hours=1260.0, canopy_ratio=0.63, drainage_idx=0.73, priority_weight=1.05),
]

VALID_D_FROST = [
    plot("D1", "shard_e", logit=-30.0, soil_ph=6.2, chill_hours=1300.0, canopy_ratio=0.65, drainage_idx=0.75, priority_weight=1.2),
    plot("D2", "shard_e", logit=-31.0, soil_ph=6.21, chill_hours=1301.0, canopy_ratio=0.651, drainage_idx=0.751, priority_weight=1.2),
]


def weights_tuple(payload: dict) -> tuple:
    return (
        payload["weights"]["soil_ph_w"],
        payload["weights"]["chill_hours_w"],
        payload["weights"]["canopy_ratio_w"],
        payload["weights"]["drainage_idx_w"],
        payload["weights"]["step_index"],
    )


class TestRetractionReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="nursery_retract_test_")
        self.db_path = str(Path(self._tmp.name) / "nursery_ledger.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _reference_valid_only(self, batches: list[tuple[str, list[PlotCandidate]]], batch_size: int = 3) -> dict:
        """Build the expected state from a ledger that never contained the retracted batch."""
        ref = NurseryRankPipeline(":memory:")
        try:
            version = 1
            for key, candidates in batches:
                outcome = ref.submit_batch(
                    key, candidates, CUTOFF_TS,
                    expected_policy_version=version,
                    micro_batch_size=batch_size,
                )
                version = outcome["policy_version"]
            return ref.rebuild_effective_state()
        finally:
            ref.close()

    def test_retract_last_batch_rebuilds_valid_only_state_and_clears_stale_holds(self) -> None:
        pipe = NurseryRankPipeline(self.db_path)
        try:
            r_a = pipe.submit_batch("valid_a", VALID_A, CUTOFF_TS, micro_batch_size=3)
            r_late = pipe.submit_batch(
                "late_bad", LATE_FROST, CUTOFF_TS,
                expected_policy_version=r_a["policy_version"], micro_batch_size=3,
            )
            self.assertEqual(r_late["quarantined_shards"], ["shard_frost"])
            self.assertEqual(
                [(h["shard_id"], h["severity"]) for h in pipe.get_epochs_snapshot()["active_holds"]],
                [("shard_frost", "quarantined")],
            )

            ret = pipe.retract_batch("late_bad", expected_policy_version=r_late["policy_version"])
            snapshot = pipe.get_epochs_snapshot()
        finally:
            pipe.close()

        reference = self._reference_valid_only([("valid_a", VALID_A)], batch_size=3)

        self.assertFalse(ret["idempotent_replay"])
        self.assertEqual(ret["status"], "retracted")
        self.assertEqual(ret["remaining_plots"], reference["total_plots"])
        self.assertEqual(ret["reconciled_grand_score_dec"], reference["grand_score_dec"])
        self.assertEqual(ret["reconciled_digest"], reference["reduction_digest"])
        self.assertEqual(ret["ranked_plots"], reference["ranked_plots"])
        self.assertEqual(weights_tuple(ret), weights_tuple(reference))
        self.assertEqual(ret["quarantined_shards"], [])
        self.assertEqual(ret["attenuated_shards"], [])
        # The retracted batch's frost hold must not survive in the new effective view.
        self.assertEqual(
            sorted((h["shard_id"], h["severity"]) for h in snapshot["active_holds"]),
            sorted((h["shard_id"], h["severity"]) for h in reference["holds"]),
        )
        self.assertEqual(snapshot["active_epoch"]["grand_score_dec"], reference["grand_score_dec"])
        self.assertEqual(snapshot["active_epoch"]["reduction_digest"], reference["reduction_digest"])

    def test_retract_middle_batch_replays_weight_trajectory_of_valid_batches(self) -> None:
        """A later valid batch must be re-aligned with the weights of the valid-only timeline."""
        pipe = NurseryRankPipeline(self.db_path)
        try:
            r_a = pipe.submit_batch("batch_A", VALID_A, CUTOFF_TS, micro_batch_size=3)
            r_l = pipe.submit_batch(
                "batch_L", LATE_FROST, CUTOFF_TS,
                expected_policy_version=r_a["policy_version"], micro_batch_size=3,
            )
            r_c = pipe.submit_batch(
                "batch_C", VALID_C, CUTOFF_TS,
                expected_policy_version=r_l["policy_version"], micro_batch_size=3,
            )
            r_d = pipe.submit_batch(
                "batch_D", VALID_D_FROST, CUTOFF_TS,
                expected_policy_version=r_c["policy_version"], micro_batch_size=3,
            )
            ret = pipe.retract_batch("batch_L", expected_policy_version=r_d["policy_version"])
            snapshot = pipe.get_epochs_snapshot()
            first_epoch_count = len(snapshot["epochs"])
        finally:
            pipe.close()

        reference = self._reference_valid_only(
            [("batch_A", VALID_A), ("batch_C", VALID_C), ("batch_D", VALID_D_FROST)],
            batch_size=3,
        )

        self.assertEqual(ret["reconciled_digest"], reference["reduction_digest"])
        self.assertEqual(ret["reconciled_grand_score_dec"], reference["grand_score_dec"])
        self.assertEqual(ret["remaining_plots"], reference["total_plots"])
        self.assertEqual([entry["plot_id"] for entry in ret["ranked_plots"]],
                         [entry["plot_id"] for entry in reference["ranked_plots"]])
        self.assertEqual(weights_tuple(ret), weights_tuple(reference))
        self.assertEqual(ret["quarantined_shards"], ["shard_e"])
        self.assertEqual(
            sorted((h["shard_id"], h["severity"]) for h in snapshot["active_holds"]),
            sorted((h["shard_id"], h["severity"]) for h in reference["holds"]),
        )
        self.assertEqual(first_epoch_count, 6)  # genesis + A/L/C/D + retraction

    def test_restart_retry_returns_original_receipt_without_new_version(self) -> None:
        pipe = NurseryRankPipeline(self.db_path)
        try:
            r_a = pipe.submit_batch("batch_A", VALID_A, CUTOFF_TS, micro_batch_size=3)
            r_l = pipe.submit_batch(
                "batch_L", LATE_FROST, CUTOFF_TS,
                expected_policy_version=r_a["policy_version"], micro_batch_size=3,
            )
            r_c = pipe.submit_batch(
                "batch_C", VALID_C, CUTOFF_TS,
                expected_policy_version=r_l["policy_version"], micro_batch_size=3,
            )
            original = pipe.retract_batch("batch_L", expected_policy_version=r_c["policy_version"])
            snapshot_before_restart = pipe.get_epochs_snapshot()
            epochs_after_first = len(snapshot_before_restart["epochs"])
            holds_after_first = snapshot_before_restart["active_holds"]
        finally:
            pipe.close()

        # Simulate a full service restart against the same durable SQLite ledger.
        restarted = NurseryRankPipeline(self.db_path)
        try:
            retry = restarted.retract_batch("batch_L")  # no expected version
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["epoch_id"], original["epoch_id"])
            self.assertEqual(retry["policy_version"], original["policy_version"])
            self.assertEqual(retry["reconciled_digest"], original["reconciled_digest"])
            self.assertEqual(retry["reconciled_grand_score_dec"], original["reconciled_grand_score_dec"])
            self.assertEqual(retry["ranked_plots"], original["ranked_plots"])
            self.assertEqual(weights_tuple(retry), weights_tuple(original))

            # Replaying the exact original HTTP request (with the stale expected version)
            # must still resolve to the same receipt instead of a 409 / new checkpoint.
            stale_retry = restarted.retract_batch(
                "batch_L", expected_policy_version=r_l["policy_version"]
            )
            self.assertTrue(stale_retry["idempotent_replay"])
            self.assertEqual(stale_retry["epoch_id"], original["epoch_id"])
            self.assertEqual(stale_retry["policy_version"], original["policy_version"])

            snapshot = restarted.get_epochs_snapshot()
            self.assertEqual(len(snapshot["epochs"]), epochs_after_first)
            self.assertEqual(len(snapshot["retraction_receipts"]), 1)
            self.assertEqual(
                sorted((h["hold_id"], h["shard_id"], h["active"]) for h in snapshot["active_holds"]),
                sorted((h["hold_id"], h["shard_id"], h["active"]) for h in holds_after_first),
            )
            self.assertEqual(
                {c["commit_key"]: c["status"] for c in snapshot["commits"]}["batch_L"],
                "retracted",
            )
        finally:
            restarted.close()

    def test_retract_only_batch_leaves_empty_nursery_baseline(self) -> None:
        pipe = NurseryRankPipeline(self.db_path)
        try:
            pipe.submit_batch("only_batch", VALID_A, CUTOFF_TS, micro_batch_size=2)
            ret = pipe.retract_batch("only_batch")
            snapshot = pipe.get_epochs_snapshot()
        finally:
            pipe.close()
        self.assertEqual(ret["remaining_plots"], 0)
        self.assertEqual(ret["ranked_plots"], [])
        self.assertEqual(ret["reconciled_grand_score_dec"], "0.000000000000000000")
        self.assertEqual(weights_tuple(ret)[:4], (0.30, 0.25, 0.20, 0.25))
        self.assertEqual(weights_tuple(ret)[4], 0)
        self.assertEqual(snapshot["active_holds"], [])

    def test_unknown_retract_key_raises_key_error(self) -> None:
        pipe = NurseryRankPipeline(self.db_path)
        try:
            with self.assertRaises(KeyError):
                pipe.retract_batch("does_not_exist")
        finally:
            pipe.close()

    def test_concurrent_commits_linearize_with_retraction_and_are_included_when_persisted(self) -> None:
        pipe = NurseryRankPipeline(self.db_path)
        errors: list[tuple[str, str]] = []
        outcomes: dict[str, dict] = {}
        barrier = threading.Barrier(6)

        def pre_commit(key: str, plots: list[PlotCandidate]) -> None:
            pipe.submit_batch(key, plots, CUTOFF_TS, micro_batch_size=5)

        for idx in range(3):
            pre_commit(f"pre_{idx}", [plot(f"PRE{idx}-{i}", f"shard_pre_{idx}") for i in range(20)])
        pipe.submit_batch("late_target", LATE_FROST, CUTOFF_TS, micro_batch_size=2)

        def retract_worker() -> None:
            try:
                barrier.wait()
                outcomes["retract"] = pipe.retract_batch("late_target")
            except Exception as exc:  # pragma: no cover - reported via assertion below
                errors.append(("retract", f"{type(exc).__name__}: {exc}"))

        def commit_worker(idx: int) -> None:
            try:
                barrier.wait()
                outcomes[f"conc_{idx}"] = pipe.submit_batch(
                    f"conc_{idx}",
                    [plot(f"CONC{idx}-{i}", f"shard_conc_{idx}") for i in range(10)],
                    CUTOFF_TS,
                    micro_batch_size=4,
                )
            except Exception as exc:  # pragma: no cover - reported via assertion below
                errors.append((f"conc_{idx}", f"{type(exc).__name__}: {exc}"))

        threads = [threading.Thread(target=retract_worker)]
        threads += [threading.Thread(target=commit_worker, args=(i,)) for i in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive(), "concurrent worker hung")

        self.assertEqual(errors, [])
        ret = outcomes["retract"]
        snapshot = pipe.get_epochs_snapshot()
        epochs_by_key = {c["commit_key"]: c["epoch_id"] for c in snapshot["commits"]}
        statuses = {c["commit_key"]: c["status"] for c in snapshot["commits"]}
        self.assertEqual(statuses["late_target"], "retracted")

        replay_keys = set(ret["replayed_commit_keys"])
        for idx in range(5):
            key = f"conc_{idx}"
            self.assertEqual(statuses[key], "committed")
            if key in replay_keys:
                # Already persisted before the retraction published -> its checkpoint is older
                # than the new retraction epoch and its plots are in the new recommendation.
                self.assertLess(epochs_by_key[key], ret["epoch_id"])
            else:
                # Serialized after the retraction -> it owns a newer checkpoint.
                self.assertGreater(epochs_by_key[key], ret["epoch_id"])

        # A later retry is a pure idempotent replay and adds no version.
        epoch_count = len(snapshot["epochs"])
        retry = pipe.retract_batch("late_target")
        self.assertTrue(retry["idempotent_replay"])
        self.assertEqual(retry["epoch_id"], ret["epoch_id"])
        self.assertEqual(len(pipe.get_epochs_snapshot()["epochs"]), epoch_count)
        pipe.close()

    def test_http_duplicate_retract_returns_original_result(self) -> None:
        pipe = NurseryRankPipeline(":memory:")
        app = NurseryHttpApp(pipe)
        try:
            import json

            raw = Path(__file__).resolve().parents[1] / "sample_data" / "montane_flora_plots.json"
            dataset = json.loads(raw.read_text(encoding="utf-8"))
            body = {
                "commit_key": "http_dup_c1",
                "season_cutoff_ts": dataset["season_cutoff_ts"],
                "expected_policy_version": 1,
                "micro_batch_size": 3,
                "plots": dataset["plots"],
            }
            status, committed = app.dispatch(
                "POST", "/api/v1/nursery/commit", json.dumps(body).encode("utf-8")
            )
            self.assertEqual(status, 200)
            retract_body = json.dumps(
                {"commit_key": "http_dup_c1", "expected_policy_version": committed["policy_version"]}
            ).encode("utf-8")
            status1, ret1 = app.dispatch("POST", "/api/v1/nursery/retract", retract_body)
            self.assertEqual(status1, 200)
            self.assertFalse(ret1["idempotent_replay"])

            # Same request again (same expected version) must be an idempotent 200 replay.
            status2, ret2 = app.dispatch("POST", "/api/v1/nursery/retract", retract_body)
            self.assertEqual(status2, 200)
            self.assertTrue(ret2["idempotent_replay"])
            self.assertEqual(ret2["epoch_id"], ret1["epoch_id"])
            self.assertEqual(ret2["policy_version"], ret1["policy_version"])
            self.assertEqual(ret2["reconciled_digest"], ret1["reconciled_digest"])
        finally:
            pipe.close()

    def test_ten_thousand_plot_retract_meets_time_and_memory_sla(self) -> None:
        plots = NurseryParityService().generate_synthetic_plots(10_000)
        pipe = NurseryRankPipeline(self.db_path)
        try:
            version = 1
            chunk_size = 1000
            for idx in range(10):
                outcome = pipe.submit_batch(
                    f"sla_batch_{idx:02d}",
                    plots[idx * chunk_size : (idx + 1) * chunk_size],
                    CUTOFF_TS,
                    expected_policy_version=version,
                    micro_batch_size=4,
                )
                version = outcome["policy_version"]
            late = [
                plot("SLA-LATE-1", "shard_sla_frost", logit=-42.0, priority_weight=1.2),
                plot("SLA-LATE-2", "shard_sla_frost", logit=-41.0, priority_weight=1.1),
            ]
            late_outcome = pipe.submit_batch(
                "sla_late", late, CUTOFF_TS,
                expected_policy_version=version, micro_batch_size=2,
            )
        finally:
            pipe.close()

        # Restart against the file ledger, then measure the withdrawal itself.
        restarted = NurseryRankPipeline(self.db_path)
        try:
            tracemalloc.start()
            started = time.perf_counter()
            try:
                result = restarted.retract_batch(
                    "sla_late", expected_policy_version=late_outcome["policy_version"]
                )
                elapsed = time.perf_counter() - started
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertFalse(result["idempotent_replay"])
            self.assertGreater(result["remaining_plots"], 9_000)
            self.assertLess(elapsed, 3.0, f"10k retract took {elapsed:.3f}s")
            self.assertLess(
                peak_bytes, 64 * 1024 * 1024,
                f"extra peak traced memory {peak_bytes / 1024 / 1024:.1f} MiB",
            )

            retry = restarted.retract_batch("sla_late")
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["epoch_id"], result["epoch_id"])
            epoch_count_after_retract = len(restarted.get_epochs_snapshot()["epochs"])
            restarted.retract_batch("sla_late")
            epoch_count_after_second_retry = len(restarted.get_epochs_snapshot()["epochs"])
            self.assertEqual(epoch_count_after_second_retry, epoch_count_after_retract)
        finally:
            restarted.close()


if __name__ == "__main__":
    unittest.main()
