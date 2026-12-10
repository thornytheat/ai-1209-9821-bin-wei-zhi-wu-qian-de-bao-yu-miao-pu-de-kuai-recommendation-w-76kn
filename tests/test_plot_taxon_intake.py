"""Unit tests for plot_taxon_intake causal cutoff, mask isolation, and canonical slicing."""

from __future__ import annotations

import unittest

from endemic_nursery_rank.plot_taxon_intake import (
    IntakeWindowPolicy,
    PlotCandidate,
    PlotTaxonIntakeService,
)


def _make_plot(
    plot_id: str,
    *,
    taxon_code: str = "ABIES_BESHHUANENSIS",
    nursery_zone: str = "gaoligong_north",
    shard_id: str = "shard_a",
    survey_ts: int = 1766100000,
    soil_ph: float = 6.0,
    chill_hours: float = 1400.0,
    canopy_ratio: float = 0.65,
    drainage_idx: float = 0.80,
    frost_logit: float = 1.2,
    priority_weight: float = 1.0,
    is_fallow: bool = False,
    is_padding: bool = False,
    is_sentinel: bool = False,
) -> PlotCandidate:
    return PlotCandidate(
        plot_id=plot_id,
        taxon_code=taxon_code,
        nursery_zone=nursery_zone,
        shard_id=shard_id,
        survey_ts=survey_ts,
        soil_ph=soil_ph,
        chill_hours=chill_hours,
        canopy_ratio=canopy_ratio,
        drainage_idx=drainage_idx,
        frost_logit=frost_logit,
        priority_weight=priority_weight,
        is_fallow=is_fallow,
        is_padding=is_padding,
        is_sentinel=is_sentinel,
    )


class TestPlotTaxonIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PlotTaxonIntakeService()
        self.cutoff = 1767000000

    def test_causal_survey_season_cutoff_rejects_future_plots(self) -> None:
        plots = [
            _make_plot("P1", survey_ts=self.cutoff - 3600),
            _make_plot("P2", survey_ts=self.cutoff),
            _make_plot("P_FUT", survey_ts=self.cutoff + 1),
        ]
        res = self.svc.filter_and_canonicalize(plots, IntakeWindowPolicy(self.cutoff))
        self.assertEqual([p.plot_id for p in res.accepted], ["P1", "P2"])
        self.assertEqual(res.rejected_future_ids, ("P_FUT",))

    def test_fallow_padding_sentinel_and_non_finite_masks_excluded(self) -> None:
        plots = [
            _make_plot("P_OK"),
            _make_plot("P_FALLOW", is_fallow=True),
            _make_plot("P_PAD", is_padding=True),
            _make_plot("P_SENT", is_sentinel=True),
            _make_plot("P_NAN", soil_ph=float("nan")),
            _make_plot("P_ZERO_W", priority_weight=0.0),
        ]
        res = self.svc.filter_and_canonicalize(plots, IntakeWindowPolicy(self.cutoff))
        self.assertEqual([p.plot_id for p in res.accepted], ["P_OK"])
        self.assertEqual(
            set(res.masked_inactive_ids),
            {"P_FALLOW", "P_PAD", "P_SENT", "P_NAN", "P_ZERO_W"},
        )

    def test_canonical_ordering_and_digest_invariant_under_shuffle(self) -> None:
        p1 = _make_plot("P3", taxon_code="TAXUS_YUNNANENSIS", nursery_zone="cangshan")
        p2 = _make_plot("P1", taxon_code="ABIES_BESHHUANENSIS", nursery_zone="gaoligong")
        p3 = _make_plot("P2", taxon_code="DAVIDIA_INVOLUCRATA", nursery_zone="emei")
        policy = IntakeWindowPolicy(self.cutoff)
        res_a = self.svc.filter_and_canonicalize([p1, p2, p3], policy, window_id="w1")
        res_b = self.svc.filter_and_canonicalize([p3, p1, p2], policy, window_id="w1")
        self.assertEqual([p.plot_id for p in res_a.accepted], ["P1", "P2", "P3"])
        self.assertEqual(res_a.canonical_digest, res_b.canonical_digest)

    def test_duplicate_plot_id_deduplication_is_deterministic(self) -> None:
        p_first = _make_plot("P_DUP", survey_ts=self.cutoff - 500, soil_ph=5.9)
        p_second = _make_plot("P_DUP", survey_ts=self.cutoff - 100, soil_ph=6.4)
        res = self.svc.filter_and_canonicalize([p_second, p_first], IntakeWindowPolicy(self.cutoff))
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0].survey_ts, self.cutoff - 500)
        self.assertEqual(res.duplicate_plot_ids, ("P_DUP",))

    def test_scope_filter_by_zone_and_taxon(self) -> None:
        plots = [
            _make_plot("P1", taxon_code="TAX_A", nursery_zone="zone_1"),
            _make_plot("P2", taxon_code="TAX_B", nursery_zone="zone_1"),
            _make_plot("P3", taxon_code="TAX_A", nursery_zone="zone_2"),
        ]
        policy = IntakeWindowPolicy(
            season_cutoff_ts=self.cutoff,
            allowed_zones=("zone_1",),
            allowed_taxa=("TAX_A",),
        )
        res = self.svc.filter_and_canonicalize(plots, policy)
        self.assertEqual([p.plot_id for p in res.accepted], ["P1"])
        self.assertEqual(res.out_of_scope_ids, ("P2", "P3"))

    def test_microbatch_slicing_and_shard_partitioning(self) -> None:
        plots = [
            _make_plot(f"P{i}", shard_id=f"shard_{i % 2}")
            for i in range(5)
        ]
        slices = self.svc.slice_microbatches(plots, batch_size=2)
        self.assertEqual(len(slices), 3)
        self.assertEqual(sum(len(s.plots) for s in slices), 5)
        grouped = self.svc.partition_by_shard(plots)
        self.assertEqual(set(grouped.keys()), {"shard_0", "shard_1"})
        self.assertEqual(len(grouped["shard_0"]), 3)
        self.assertEqual(len(grouped["shard_1"]), 2)

    def test_summarize_coverage_and_invalid_batch_size(self) -> None:
        plots = [
            _make_plot("P1", taxon_code="TAX_A", nursery_zone="z1"),
            _make_plot("P2", taxon_code="TAX_A", nursery_zone="z2"),
            _make_plot("P3", is_fallow=True),
        ]
        res = self.svc.filter_and_canonicalize(plots, IntakeWindowPolicy(self.cutoff))
        summary = self.svc.summarize_coverage(res)
        self.assertEqual(summary["accepted_count"], 2)
        self.assertEqual(summary["masked_inactive_count"], 1)
        self.assertEqual(summary["taxon_counts"], {"TAX_A": 2})
        with self.assertRaises(ValueError):
            self.svc.slice_microbatches(res.accepted, batch_size=0)


if __name__ == "__main__":
    unittest.main()
