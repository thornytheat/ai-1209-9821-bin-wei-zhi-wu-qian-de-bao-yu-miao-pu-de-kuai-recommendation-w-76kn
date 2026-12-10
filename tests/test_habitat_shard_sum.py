"""Unit tests for habitat_shard_sum 30-digit Decimal canonical pairwise reduction."""

from __future__ import annotations

import random
import unittest

from endemic_nursery_rank.habitat_shard_sum import HabitatShardSumService
from endemic_nursery_rank.microclim_align import AlignedPlotVector


def _vec(
    pid: str,
    shard: str,
    signal: float,
    weight: float = 1.0,
    taxon: str = "ABIES_BESHHUANENSIS",
    zone: str = "gaoligong_north",
) -> AlignedPlotVector:
    return AlignedPlotVector(
        plot_id=pid,
        taxon_code=taxon,
        nursery_zone=zone,
        shard_id=shard,
        z_soil_ph=0.0,
        z_chill_hours=0.0,
        z_canopy_ratio=0.0,
        z_drainage_idx=0.0,
        suitability_signal=signal,
        confidence_weight=0.9,
        priority_weight=weight,
        frost_logit=1.0,
        policy_version=1,
    )


class TestHabitatShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HabitatShardSumService()

    def test_exact_order_invariance_with_large_and_tiny_magnitudes(self) -> None:
        vecs = [
            _vec("P_BIG_POS", "s1", 1e12, 1.0),
            _vec("P_TINY_1", "s2", 1e-6, 1.0),
            _vec("P_TINY_2", "s3", 2.5e-6, 1.0),
            _vec("P_BIG_NEG", "s1", -1e12, 1.0),
            _vec("P_TINY_3", "s2", 3.5e-6, 1.0),
        ]
        ref = self.svc.reduce_contributions(self.svc.build_contributions(vecs))
        shuffled = list(vecs)
        random.Random(42).shuffle(shuffled)
        alt = self.svc.reduce_contributions(self.svc.build_contributions(shuffled))
        self.assertEqual(ref.grand_score_dec, alt.grand_score_dec)
        self.assertEqual(ref.reduction_digest, alt.reduction_digest)
        self.assertEqual(ref.grand_score_dec, "0.000007000000000000")

    def test_shard_repartition_invariance(self) -> None:
        vecs_a = [
            _vec("P1", "shard_1", 0.4123456789, 1.2, taxon="T1", zone="z1"),
            _vec("P2", "shard_1", 0.7890123456, 1.5, taxon="T2", zone="z2"),
            _vec("P3", "shard_2", -0.1543219876, 0.9, taxon="T1", zone="z2"),
        ]
        vecs_b = [
            _vec("P1", "shard_x", 0.4123456789, 1.2, taxon="T1", zone="z1"),
            _vec("P2", "shard_y", 0.7890123456, 1.5, taxon="T2", zone="z2"),
            _vec("P3", "shard_z", -0.1543219876, 0.9, taxon="T1", zone="z2"),
        ]
        sum_a = self.svc.reduce_contributions(self.svc.build_contributions(vecs_a))
        sum_b = self.svc.reduce_contributions(self.svc.build_contributions(vecs_b))
        self.assertEqual(sum_a.grand_score_dec, sum_b.grand_score_dec)
        self.assertEqual(sum_a.weighted_mean_dec, sum_b.weighted_mean_dec)
        self.assertEqual(sum_a.reduction_digest, sum_b.reduction_digest)

    def test_exact_late_plot_retraction_restores_original_digest(self) -> None:
        base_vecs = [
            _vec("P1", "s1", 0.625, 1.3),
            _vec("P2", "s2", 0.875, 1.1),
            _vec("P3", "s1", -0.250, 0.8),
        ]
        late_vec = _vec("P_LATE", "s3", 1e9 + 0.123456, 2.0)
        base_contribs = self.svc.build_contributions(base_vecs)
        base_summary = self.svc.reduce_contributions(base_contribs)

        combined = self.svc.build_contributions(base_vecs + [late_vec])
        retracted = self.svc.retract_contributions(combined, ("P_LATE",))
        self.assertEqual(retracted.grand_score_dec, base_summary.grand_score_dec)
        self.assertEqual(retracted.reduction_digest, base_summary.reduction_digest)
        self.assertEqual(retracted.total_plots, base_summary.total_plots)

    def test_deterministic_tie_breaking_in_reranking(self) -> None:
        vecs = [
            _vec("P_C", "s2", 0.5, 1.0, taxon="TAX_B", zone="z1"),
            _vec("P_A", "s1", 0.5, 1.0, taxon="TAX_A", zone="z1"),
            _vec("P_B", "s3", 0.5, 1.0, taxon="TAX_A", zone="z2"),
        ]
        summary = self.svc.reduce_contributions(self.svc.build_contributions(vecs))
        self.assertEqual(
            [e.plot_id for e in summary.ranked_plots],
            ["P_A", "P_B", "P_C"],
        )

    def test_shard_multiplier_zero_quarantines_shard_from_contributions(self) -> None:
        vecs = [
            _vec("P1", "shard_ok", 0.8, 1.0),
            _vec("P2", "shard_bad", 9.9, 1.0),
        ]
        contribs = self.svc.build_contributions(
            vecs,
            shard_multipliers={"shard_ok": 1.0, "shard_bad": 0.0},
        )
        self.assertEqual([c.plot_id for c in contribs], ["P1"])

    def test_empty_reduction_and_empty_shard_aggregate(self) -> None:
        summary = self.svc.reduce_contributions(())
        self.assertEqual(summary.total_plots, 0)
        self.assertEqual(summary.grand_score_dec, "0.000000000000000000")
        shard_agg = self.svc.aggregate_shard("shard_missing", ())
        self.assertEqual(shard_agg.active_count, 0)
        self.assertEqual(shard_agg.plot_ids, ())

    def test_per_taxon_and_per_zone_means_computed_independently(self) -> None:
        vecs = [
            _vec("P1", "s1", 1.0, 2.0, taxon="TAX_1", zone="Z_A"),
            _vec("P2", "s1", 2.0, 2.0, taxon="TAX_1", zone="Z_B"),
            _vec("P3", "s2", 4.0, 1.0, taxon="TAX_2", zone="Z_A"),
        ]
        summary = self.svc.reduce_contributions(self.svc.build_contributions(vecs))
        self.assertEqual(summary.per_taxon_means["TAX_1"], "1.500000000000000000")
        self.assertEqual(summary.per_taxon_means["TAX_2"], "4.000000000000000000")
        self.assertEqual(summary.per_zone_means["Z_A"], "2.000000000000000000")


if __name__ == "__main__":
    unittest.main()
