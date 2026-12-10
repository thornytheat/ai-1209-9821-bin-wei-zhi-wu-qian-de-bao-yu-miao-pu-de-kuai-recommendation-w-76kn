"""Unit tests for nursery_parity cross-topology equivalence, fault replay, and memory scaling."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from endemic_nursery_rank.nursery_parity import NurseryParityService
from endemic_nursery_rank.plot_taxon_intake import PlotCandidate


def _load_montane() -> tuple[int, list[PlotCandidate]]:
    root = Path(__file__).resolve().parents[1]
    raw = json.loads((root / "sample_data" / "montane_flora_plots.json").read_text(encoding="utf-8"))
    return int(raw["season_cutoff_ts"]), [PlotCandidate.from_mapping(row) for row in raw["plots"]]


class TestNurseryParity(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = NurseryParityService()
        self.cutoff_ts, self.plots = _load_montane()

    def test_six_topology_parity_matches_full_batch_reference(self) -> None:
        report = self.svc.run_parity_suite(self.plots, self.cutoff_ts)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.accum_weights_equal)
        self.assertEqual(len(report.cases), 6)
        self.assertEqual(report.max_drift, 0.0)
        digests = {case.reduction_digest for case in report.cases}
        self.assertEqual(len(digests), 1)

    def test_fault_replay_isolates_rollback_across_three_modules(self) -> None:
        report = self.svc.run_fault_replay(self.plots, self.cutoff_ts)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.stale_accum_rejected)
        self.assertTrue(report.stale_frost_rejected)
        self.assertTrue(report.stale_db_lock_rejected)
        self.assertTrue(report.rollback_isolated)
        self.assertTrue(report.retraction_exact)

    def test_tracemalloc_linear_memory_baseline_passes(self) -> None:
        mem = self.svc.probe_linear_memory(small_n=50, large_n=200)
        self.assertTrue(mem.linear_memory_ok)
        self.assertGreater(mem.large_peak_kb, 0.0)
        self.assertLess(mem.bytes_per_item_large, 16384.0)

    def test_synthetic_plot_generator_is_deterministic(self) -> None:
        a = self.svc.generate_synthetic_plots(25)
        b = self.svc.generate_synthetic_plots(25)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 25)

    def test_parity_holds_on_karst_dataset(self) -> None:
        root = Path(__file__).resolve().parents[1]
        raw = json.loads((root / "sample_data" / "karst_flora_plots.json").read_text(encoding="utf-8"))
        plots = [PlotCandidate.from_mapping(row) for row in raw["plots"]]
        report = self.svc.run_parity_suite(plots, int(raw["season_cutoff_ts"]), seed=101)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.max_drift, 0.0)

    def test_parity_with_empty_candidate_list_is_safe(self) -> None:
        report = self.svc.run_parity_suite([], self.cutoff_ts)
        self.assertTrue(report.all_passed)
        for case in report.cases:
            self.assertEqual(case.active_count, 0)

    def test_probe_linear_memory_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.probe_linear_memory(small_n=5, large_n=50)
        with self.assertRaises(ValueError):
            self.svc.probe_linear_memory(small_n=100, large_n=100)


if __name__ == "__main__":
    unittest.main()
