"""Unit tests for frost_risk_guard outlier shard quarantine and extreme-logit normalization."""

from __future__ import annotations

import math
import unittest

from endemic_nursery_rank.frost_risk_guard import (
    FrostGuardPolicy,
    FrostRiskGuardService,
    StaleFrostPolicyError,
)
from endemic_nursery_rank.microclim_align import AlignedPlotVector


def _vec(pid: str, shard: str, sig: float, frost_logit: float = 1.0) -> AlignedPlotVector:
    return AlignedPlotVector(
        plot_id=pid,
        taxon_code="TAXUS_YUNNANENSIS",
        nursery_zone="cangshan_east",
        shard_id=shard,
        z_soil_ph=0.0,
        z_chill_hours=0.0,
        z_canopy_ratio=0.0,
        z_drainage_idx=0.0,
        suitability_signal=sig,
        confidence_weight=0.9,
        priority_weight=1.0,
        frost_logit=frost_logit,
        policy_version=1,
    )


class TestFrostRiskGuard(unittest.TestCase):
    def test_extreme_positive_and_negative_logits_normalize_without_overflow(self) -> None:
        weights = FrostRiskGuardService.normalize_extreme_logits(
            {"s1": 1000.0, "s2": 999.0, "s3": -1000.0}
        )
        self.assertEqual(len(weights), 3)
        for item in weights:
            self.assertTrue(math.isfinite(item.norm_weight))
            self.assertGreaterEqual(item.norm_weight, 0.0)
            self.assertLessEqual(item.norm_weight, 1.0)
        self.assertAlmostEqual(sum(w.norm_weight for w in weights), 1.0, places=12)

        neg_weights = FrostRiskGuardService.normalize_extreme_logits(
            {"a": -1000.0, "b": -1001.0}
        )
        self.assertAlmostEqual(sum(w.norm_weight for w in neg_weights), 1.0, places=12)
        self.assertGreater(neg_weights[0].norm_weight, neg_weights[1].norm_weight)

    def test_outlier_frost_shard_quarantined_and_moderate_drift_attenuated(self) -> None:
        svc = FrostRiskGuardService(
            FrostGuardPolicy(
                policy_version=1,
                attenuate_z_threshold=2.2,
                quarantine_z_threshold=5.0,
                attenuation_factor=0.25,
            )
        )
        vecs = [
            _vec("P1", "s1", 0.50, 1.0),
            _vec("P2", "s2", 0.52, 1.1),
            _vec("P3", "s3", 0.48, 0.9),
            _vec("P4", "s4", 0.51, 1.0),
            _vec("P5", "s_drift", 0.60, 0.8),
            _vec("P6", "s_outlier", 3.50, 1.0),
        ]
        dec = svc.evaluate_shards(vecs, request_policy_version=1)
        self.assertIn("s_outlier", dec.quarantined_shards)
        self.assertEqual(dec.shard_multipliers["s_outlier"], 0.0)
        self.assertIn("s_drift", dec.attenuated_shards)
        self.assertAlmostEqual(dec.shard_multipliers["s_drift"], 0.25)
        self.assertAlmostEqual(dec.weight_sum, 1.0, places=12)

    def test_extreme_freeze_logit_triggers_quarantine(self) -> None:
        svc = FrostRiskGuardService(FrostGuardPolicy(policy_version=1, quarantine_logit_floor=-20.0))
        vecs = [
            _vec("P1", "s_safe", 0.5, 1.5),
            _vec("P2", "s_frost", 0.5, -35.0),
        ]
        dec = svc.evaluate_shards(vecs, request_policy_version=1)
        self.assertEqual(dec.quarantined_shards, ("s_frost",))
        self.assertEqual(dec.shard_multipliers["s_frost"], 0.0)
        self.assertAlmostEqual(dec.weight_sum, 1.0, places=12)

    def test_stale_policy_version_raises_error(self) -> None:
        svc = FrostRiskGuardService(FrostGuardPolicy(policy_version=2))
        with self.assertRaises(StaleFrostPolicyError):
            svc.evaluate_shards([_vec("P1", "s1", 0.5, 1.0)], request_policy_version=1)

    def test_advance_policy_version_blocks_previous_version(self) -> None:
        svc = FrostRiskGuardService(FrostGuardPolicy(policy_version=1))
        svc.advance_policy_version(3)
        self.assertEqual(svc.active_policy_version, 3)
        with self.assertRaises(ValueError):
            svc.advance_policy_version(2)
        with self.assertRaises(StaleFrostPolicyError):
            svc.evaluate_shards([_vec("P1", "s1", 0.4, 1.0)], request_policy_version=1)

    def test_all_shards_quarantined_returns_zero_weight_sum(self) -> None:
        svc = FrostRiskGuardService(FrostGuardPolicy(policy_version=1, quarantine_logit_floor=-10.0))
        vecs = [_vec("P1", "s_bad", 0.2, -50.0)]
        dec = svc.evaluate_shards(vecs, request_policy_version=1)
        self.assertEqual(dec.quarantined_shards, ("s_bad",))
        self.assertEqual(dec.weight_sum, 0.0)

    def test_empty_vector_sequence_returns_empty_decision(self) -> None:
        svc = FrostRiskGuardService(FrostGuardPolicy(policy_version=1))
        dec = svc.evaluate_shards((), request_policy_version=1)
        self.assertEqual(dec.assessments, ())
        self.assertEqual(dec.weights, ())
        self.assertEqual(dec.weight_sum, 0.0)


if __name__ == "__main__":
    unittest.main()
