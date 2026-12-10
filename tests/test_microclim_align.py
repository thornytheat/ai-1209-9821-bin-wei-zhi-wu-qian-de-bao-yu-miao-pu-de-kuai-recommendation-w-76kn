"""Unit tests for microclim_align offset-shifted moments, zero-variance guard, and freeze confidence."""

from __future__ import annotations

import math
import unittest

from endemic_nursery_rank.microclim_align import MicroclimAlignService
from endemic_nursery_rank.plot_taxon_intake import PlotCandidate


def _plot(
    pid: str,
    soil_ph: float,
    chill_hours: float,
    canopy_ratio: float,
    drainage_idx: float,
    frost_logit: float = 1.0,
) -> PlotCandidate:
    return PlotCandidate(
        plot_id=pid,
        taxon_code="ABIES_BESHHUANENSIS",
        nursery_zone="gaoligong_north",
        shard_id="shard_a",
        survey_ts=1766100000,
        soil_ph=soil_ph,
        chill_hours=chill_hours,
        canopy_ratio=canopy_ratio,
        drainage_idx=drainage_idx,
        frost_logit=frost_logit,
        priority_weight=1.0,
    )


class TestMicroclimAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = MicroclimAlignService()

    def test_offset_shifted_variance_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        state = self.svc.compute_moment_state("chill_hours", vals)
        baseline = self.svc.finalize_baseline(state)
        self.assertAlmostEqual(baseline.mean, offset + 2.5, places=6)
        self.assertAlmostEqual(baseline.variance, 1.25, places=10)
        self.assertAlmostEqual(baseline.std_dev, math.sqrt(1.25), places=10)
        self.assertFalse(baseline.is_degenerate)

    def test_parallel_slice_moment_merge_matches_full_batch_exactly(self) -> None:
        offset = 1e8
        plots = [
            _plot(f"P{i}", 5.5 + i * 0.2, offset + i * 0.5, 0.5 + i * 0.04, 0.7 + i * 0.03)
            for i in range(8)
        ]
        full_base = self.svc.fit_baselines_from_slices((plots,))
        micro_base = self.svc.fit_baselines_from_slices((plots[:2], plots[2:5], plots[5:]))
        for trait in ("soil_ph", "chill_hours", "canopy_ratio", "drainage_idx"):
            self.assertAlmostEqual(full_base[trait].mean, micro_base[trait].mean, places=12)
            self.assertAlmostEqual(full_base[trait].variance, micro_base[trait].variance, places=12)
            self.assertAlmostEqual(full_base[trait].std_dev, micro_base[trait].std_dev, places=12)

    def test_zero_variance_constant_trait_produces_zero_zscore_without_nan(self) -> None:
        plots = [
            _plot("P1", 6.2, 1200.0, 0.7, 0.8),
            _plot("P2", 6.2, 1200.0, 0.7, 0.8),
            _plot("P3", 6.2, 1200.0, 0.7, 0.8),
        ]
        report = self.svc.align_plots(plots)
        self.assertFalse(report.empty_nursery_fallback)
        for baseline in report.baselines.values():
            self.assertTrue(baseline.is_degenerate)
            self.assertEqual(baseline.std_dev, 0.0)
        for vec in report.aligned:
            self.assertEqual(vec.trait_tuple(), (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(math.isfinite(vec.suitability_signal))

    def test_empty_nursery_returns_safe_fallback(self) -> None:
        report = self.svc.align_plots(())
        self.assertTrue(report.empty_nursery_fallback)
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.aligned, ())
        self.assertTrue(all(b.is_degenerate for b in report.baselines.values()))

    def test_extreme_freeze_logits_remain_finite_and_bounded(self) -> None:
        high_conf = self.svc.safe_freeze_confidence(1000.0)
        low_conf = self.svc.safe_freeze_confidence(-1000.0)
        nan_conf = self.svc.safe_freeze_confidence(float("nan"))
        self.assertTrue(math.isfinite(high_conf))
        self.assertTrue(math.isfinite(low_conf))
        self.assertAlmostEqual(high_conf, 1.0, places=12)
        self.assertGreater(low_conf, 0.0)
        self.assertAlmostEqual(low_conf, 1e-4, places=12)
        self.assertAlmostEqual(nan_conf, 1e-4, places=12)

    def test_align_plots_order_invariant_across_input_permutations(self) -> None:
        plots = [
            _plot("P3", 6.5, 1500.0, 0.75, 0.85, frost_logit=2.0),
            _plot("P1", 5.5, 1100.0, 0.55, 0.65, frost_logit=-1.0),
            _plot("P2", 6.0, 1300.0, 0.65, 0.75, frost_logit=0.5),
        ]
        rep_a = self.svc.align_plots(plots)
        rep_b = self.svc.align_plots(list(reversed(plots)))
        self.assertEqual(
            [v.plot_id for v in rep_a.aligned],
            [v.plot_id for v in rep_b.aligned],
        )
        for va, vb in zip(rep_a.aligned, rep_b.aligned):
            self.assertAlmostEqual(va.suitability_signal, vb.suitability_signal, places=12)

    def test_mismatched_trait_merge_raises_value_error(self) -> None:
        s1 = self.svc.compute_moment_state("soil_ph", [5.5, 6.0])
        s2 = self.svc.compute_moment_state("chill_hours", [1200.0, 1300.0])
        with self.assertRaises(ValueError):
            self.svc.merge_moment_states(s1, s2)


if __name__ == "__main__":
    unittest.main()
