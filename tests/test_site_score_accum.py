"""Unit tests for site_score_accum micro-batch parity, norm cap, decay, and version fencing."""

from __future__ import annotations

import math
import unittest

from endemic_nursery_rank.microclim_align import AlignedPlotVector
from endemic_nursery_rank.site_score_accum import (
    AccumConfig,
    FeatureWeights,
    MicroBatchGrad,
    PolicyVersionFenceError,
    SiteScoreAccumService,
)


def _aligned(pid: str, z: tuple[float, float, float, float], sig: float) -> AlignedPlotVector:
    return AlignedPlotVector(
        plot_id=pid,
        taxon_code="DAVIDIA_INVOLUCRATA",
        nursery_zone="emei_midslope",
        shard_id="shard_a",
        z_soil_ph=z[0],
        z_chill_hours=z[1],
        z_canopy_ratio=z[2],
        z_drainage_idx=z[3],
        suitability_signal=sig,
        confidence_weight=0.85,
        priority_weight=1.1,
        frost_logit=1.5,
        policy_version=1,
    )


class TestSiteScoreAccum(unittest.TestCase):
    def test_microbatch_accumulation_equals_full_batch_update(self) -> None:
        plots = [
            _aligned("P1", (0.5, -0.3, 0.2, 0.4), 0.3),
            _aligned("P2", (-0.4, 0.8, -0.1, 0.2), 0.5),
            _aligned("P3", (0.2, 0.1, 0.6, -0.5), 0.2),
            _aligned("P4", (-0.3, -0.6, -0.7, -0.1), 0.1),
        ]
        full_svc = SiteScoreAccumService()
        full_grad = full_svc.compute_microbatch_gradient("full", plots, policy_version=1)
        full_svc.accumulate(full_grad)
        res_full = full_svc.flush_step()

        micro_svc = SiteScoreAccumService()
        for idx, item in enumerate(plots):
            g = micro_svc.compute_microbatch_gradient(f"m{idx}", [item], policy_version=1)
            micro_svc.accumulate(g)
        res_micro = micro_svc.flush_step()

        self.assertEqual(res_full.weights.as_tuple(), res_micro.weights.as_tuple())
        self.assertAlmostEqual(res_full.raw_l2_norm, res_micro.raw_l2_norm, places=12)

    def test_l2_norm_clipping_caps_huge_gradients_without_overflow(self) -> None:
        svc = SiteScoreAccumService(config=AccumConfig(max_l2_norm=1.0))
        huge_grad = MicroBatchGrad(
            batch_key="huge",
            policy_version=1,
            sample_count=1,
            grad_sum_vec=(1e160, -1e160, 0.0, 0.0),
        )
        svc.accumulate(huge_grad)
        res = svc.flush_step()
        self.assertTrue(res.was_clipped)
        self.assertTrue(math.isfinite(res.clipped_l2_norm))
        self.assertAlmostEqual(res.clipped_l2_norm, 1.0, places=9)
        self.assertTrue(all(math.isfinite(w) for w in res.weights.as_tuple()))

    def test_season_decay_learning_rate_schedule(self) -> None:
        cfg = AccumConfig(base_lr=0.1, season_decay=0.5, min_lr=0.01)
        svc = SiteScoreAccumService(config=cfg)
        self.assertAlmostEqual(svc.effective_learning_rate(0), 0.1)
        self.assertAlmostEqual(svc.effective_learning_rate(1), 0.05)
        self.assertAlmostEqual(svc.effective_learning_rate(2), 0.025)
        self.assertAlmostEqual(svc.effective_learning_rate(10), 0.01)

    def test_policy_version_fence_rejects_stale_gradient(self) -> None:
        svc = SiteScoreAccumService()
        stale = MicroBatchGrad("k_stale", policy_version=99, sample_count=2, grad_sum_vec=(0.1, 0.1, 0.1, 0.1))
        with self.assertRaises(PolicyVersionFenceError):
            svc.accumulate(stale)

    def test_reset_to_checkpoint_purges_buffered_gradients_and_bumps_version(self) -> None:
        svc = SiteScoreAccumService()
        snap = svc.current_weights
        g = MicroBatchGrad("partial", policy_version=1, sample_count=3, grad_sum_vec=(0.4, 0.2, 0.1, 0.3))
        svc.accumulate(g)
        self.assertEqual(svc.buffered_samples, 3)

        restored = svc.reset_to_checkpoint(snap, new_policy_version=2)
        self.assertEqual(svc.buffered_samples, 0)
        self.assertEqual(restored.policy_version, 2)
        with self.assertRaises(PolicyVersionFenceError):
            svc.accumulate(g)

    def test_empty_flush_is_noop(self) -> None:
        svc = SiteScoreAccumService()
        before = svc.current_weights
        res = svc.flush_step()
        self.assertEqual(res.accumulated_samples, 0)
        self.assertEqual(res.weights, before)

    def test_feature_weights_json_roundtrip_and_non_finite_rejection(self) -> None:
        w = FeatureWeights(0.31, 0.24, 0.22, 0.23, policy_version=3, step_index=5)
        restored = FeatureWeights.from_json(w.to_json())
        self.assertEqual(w, restored)

        svc = SiteScoreAccumService()
        bad = MicroBatchGrad("bad", policy_version=1, sample_count=1, grad_sum_vec=(float("nan"), 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            svc.accumulate(bad)


if __name__ == "__main__":
    unittest.main()
