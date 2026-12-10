"""Cross-topology parity verifier, fault-replay harness, and tracemalloc O(N) memory probe."""

from __future__ import annotations

from decimal import Decimal
import random
import tracemalloc
from typing import Sequence

from endemic_nursery_rank.botanic_wal_db import BotanicWalDbService, OptimisticLockConflictError
from endemic_nursery_rank.frost_risk_guard import (
    FrostGuardPolicy,
    FrostRiskGuardService,
    StaleFrostPolicyError,
)
from endemic_nursery_rank.habitat_shard_sum import HabitatReductionSummary, HabitatShardSumService
from endemic_nursery_rank.microclim_align import MicroclimAlignService
from endemic_nursery_rank.plot_taxon_intake import (
    IntakeWindowPolicy,
    PlotCandidate,
    PlotTaxonIntakeService,
)
from endemic_nursery_rank.site_score_accum import (
    FeatureWeights,
    PolicyVersionFenceError,
    SiteScoreAccumService,
)

from .contracts import (
    FaultReplayReport,
    MemoryBaselineReport,
    ParityCaseResult,
    ParitySuiteReport,
)


class NurseryParityService:
    """Verifies exact numerical parity across topologies and O(N) memory behavior."""

    def __init__(self) -> None:
        self._intake = PlotTaxonIntakeService()
        self._align = MicroclimAlignService()
        self._reducer = HabitatShardSumService()

    def _run_topology(
        self,
        candidates: Sequence[PlotCandidate],
        policy: IntakeWindowPolicy,
        batch_size: int | None,
    ) -> tuple[HabitatReductionSummary, tuple[float, float, float, float]]:
        intake_res = self._intake.filter_and_canonicalize(candidates, policy)
        if batch_size is None:
            slices = (intake_res.accepted,) if intake_res.accepted else ()
        else:
            slices = tuple(part.plots for part in self._intake.slice_microbatches(intake_res.accepted, batch_size))

        baselines = self._align.fit_baselines_from_slices(slices)
        accum = SiteScoreAccumService()
        all_contribs = []
        for idx, chunk in enumerate(slices):
            aligned_report = self._align.align_plots(chunk, policy_version=1, baselines=baselines)
            all_contribs.extend(self._reducer.build_contributions(aligned_report.aligned))
            grad = accum.compute_microbatch_gradient(f"slice_{idx}", aligned_report.aligned, policy_version=1)
            accum.accumulate(grad)

        step_res = accum.flush_step()
        return self._reducer.reduce_contributions(all_contribs), step_res.weights.as_tuple()

    @staticmethod
    def _inject_noise_plots(plots: Sequence[PlotCandidate], cutoff_ts: int) -> list[PlotCandidate]:
        return list(plots) + [
            PlotCandidate("NOISE-FALLOW-01", "ABIES_BESHHUANENSIS", "gaoligong_north", "shard_noise", cutoff_ts - 100, 99.0, 99999.0, 0.99, 0.99, 50.0, 5.0, is_fallow=True),
            PlotCandidate("NOISE-PADDING-02", "DAVIDIA_INVOLUCRATA", "emei_midslope", "shard_noise", cutoff_ts - 50, -100.0, -5000.0, 0.0, 0.0, -50.0, 3.0, is_padding=True),
            PlotCandidate("NOISE-SENTINEL-03", "TAXUS_YUNNANENSIS", "cangshan_east", "shard_noise", cutoff_ts - 25, float("nan"), 0.0, 0.5, 0.5, 0.0, 2.0, is_sentinel=True),
            PlotCandidate("NOISE-FUTURE-04", "CATHAYA_ARGYROPHYLLA", "jinfo_ridge", "shard_noise", cutoff_ts + 86400, 8.5, 2400.0, 0.9, 0.9, 4.0, 4.0),
        ]

    @staticmethod
    def _repartition_shards(plots: Sequence[PlotCandidate], shard_count: int = 5) -> list[PlotCandidate]:
        return [
            PlotCandidate(
                item.plot_id, item.taxon_code, item.nursery_zone, f"repart_shard_{idx % shard_count}",
                item.survey_ts, item.soil_ph, item.chill_hours, item.canopy_ratio,
                item.drainage_idx, item.frost_logit, item.priority_weight,
                item.is_fallow, item.is_padding, item.is_sentinel,
            )
            for idx, item in enumerate(plots)
        ]

    def run_parity_suite(
        self,
        candidates: Sequence[PlotCandidate],
        season_cutoff_ts: int,
        seed: int = 9821,
    ) -> ParitySuiteReport:
        """Compare 6 execution topologies against full-batch reference for exact invariance."""
        policy = IntakeWindowPolicy(season_cutoff_ts=season_cutoff_ts)
        ref_summary, ref_weights = self._run_topology(candidates, policy, batch_size=None)
        ref_top = tuple(entry.plot_id for entry in ref_summary.ranked_plots[:5])

        shuffled = list(candidates)
        random.Random(seed).shuffle(shuffled)
        modes: list[tuple[str, Sequence[PlotCandidate], int | None]] = [
            ("full_batch", candidates, None),
            ("single_item", candidates, 1),
            ("micro_batch_3", candidates, 3),
            ("shuffled_order", shuffled, 2),
            ("multi_shard_repartitioned", self._repartition_shards(shuffled, 5), 3),
            ("padded_with_fallow_and_future", self._inject_noise_plots(shuffled, season_cutoff_ts), 2),
        ]

        cases: list[ParityCaseResult] = []
        max_drift = 0.0
        weights_match = True
        for mode_name, dataset, bsz in modes:
            summary, weights = self._run_topology(dataset, policy, batch_size=bsz)
            top_ids = tuple(entry.plot_id for entry in summary.ranked_plots[:5])
            drift = max(
                abs(float(Decimal(summary.grand_score_dec) - Decimal(ref_summary.grand_score_dec))),
                abs(float(Decimal(summary.weighted_mean_dec) - Decimal(ref_summary.weighted_mean_dec))),
            )
            max_drift = max(max_drift, drift)
            w_ok = all(abs(weights[i] - ref_weights[i]) <= 1e-12 for i in range(4))
            weights_match = weights_match and w_ok
            matched = (
                summary.reduction_digest == ref_summary.reduction_digest
                and summary.grand_score_dec == ref_summary.grand_score_dec
                and top_ids == ref_top
                and w_ok
            )
            cases.append(
                ParityCaseResult(
                    mode_name, summary.total_plots, summary.grand_score_dec,
                    summary.weighted_mean_dec, top_ids, summary.reduction_digest, matched, drift,
                )
            )

        return ParitySuiteReport(
            reference_mode="full_batch",
            all_passed=all(c.matches_reference for c in cases) and weights_match,
            cases=tuple(cases),
            max_drift=max_drift,
            accum_weights_equal=weights_match,
        )

    @staticmethod
    def generate_synthetic_plots(count: int, base_ts: int = 1766000000) -> list[PlotCandidate]:
        """Generate deterministic synthetic conservation nursery plots for memory/bench probes."""
        taxa = ("ABIES_BESHHUANENSIS", "DAVIDIA_INVOLUCRATA", "TAXUS_YUNNANENSIS", "CATHAYA_ARGYROPHYLLA")
        zones = ("gaoligong_north", "emei_midslope", "cangshan_east", "jinfo_ridge")
        return [
            PlotCandidate(
                f"SYN-{idx:05d}", taxa[idx % 4], zones[idx % 4], f"shard_{idx % 6}",
                base_ts + (idx % 500) * 60, 5.2 + (idx % 23) * 0.11, 950.0 + (idx % 47) * 14.5,
                0.35 + (idx % 19) * 0.03, 0.45 + (idx % 17) * 0.03, -1.5 + (idx % 13) * 0.45,
                0.8 + (idx % 7) * 0.15,
            )
            for idx in range(count)
        ]

    def probe_linear_memory(self, small_n: int = 50, large_n: int = 200) -> MemoryBaselineReport:
        """Measure peak allocation via tracemalloc at two scales to confirm O(N) memory."""
        if small_n < 10 or large_n <= small_n:
            raise ValueError("Require 10 <= small_n < large_n")

        def _measure(n_items: int) -> float:
            plots = self.generate_synthetic_plots(n_items)
            policy = IntakeWindowPolicy(season_cutoff_ts=1767225600)
            tracemalloc.start()
            try:
                self._run_topology(plots, policy, batch_size=24)
                _, peak_bytes = tracemalloc.get_traced_memory()
                return peak_bytes / 1024.0
            finally:
                tracemalloc.stop()

        small_kb = _measure(small_n)
        large_kb = _measure(large_n)
        ratio = large_kb / max(small_kb, 1e-6)
        bytes_per_item = (large_kb * 1024.0) / large_n
        linear_ok = ratio <= ((large_n / small_n) * 2.2) and bytes_per_item <= 16384.0
        return MemoryBaselineReport(
            small_n, large_n, round(small_kb, 2), round(large_kb, 2),
            round(bytes_per_item, 2), round(ratio, 3), linear_ok,
        )

    def run_fault_replay(
        self,
        candidates: Sequence[PlotCandidate],
        season_cutoff_ts: int,
    ) -> FaultReplayReport:
        """Verify parity, cross-module rollback isolation, stale-version fencing, and retraction."""
        parity = self.run_parity_suite(candidates, season_cutoff_ts)
        policy = IntakeWindowPolicy(season_cutoff_ts=season_cutoff_ts)
        intake_res = self._intake.filter_and_canonicalize(candidates, policy)
        aligned_res = self._align.align_plots(intake_res.accepted, policy_version=1)
        contribs = self._reducer.build_contributions(aligned_res.aligned)
        base_summary = self._reducer.reduce_contributions(contribs)

        late_plot = PlotCandidate(
            "LATE-RETRACT-900", "DAVIDIA_INVOLUCRATA", "emei_midslope", "shard_late",
            season_cutoff_ts - 10, 6.3, 1320.0, 0.66, 0.78, 1.4, 1.2,
        )
        late_aligned = self._align.align_plots((late_plot,), policy_version=1, baselines=aligned_res.baselines)
        retracted = self._reducer.retract_contributions(
            contribs + self._reducer.build_contributions(late_aligned.aligned), ("LATE-RETRACT-900",)
        )
        retraction_exact = (
            retracted.reduction_digest == base_summary.reduction_digest
            and retracted.grand_score_dec == base_summary.grand_score_dec
        )

        db = BotanicWalDbService(":memory:")
        accum = SiteScoreAccumService()
        guard = FrostRiskGuardService(FrostGuardPolicy(policy_version=1))
        try:
            g1 = accum.compute_microbatch_gradient("k1", aligned_res.aligned, policy_version=1)
            accum.accumulate(g1)
            step1 = accum.flush_step()
            db.commit_batch(
                "fault_commit_1", 1, base_summary.reduction_digest, ("shard_alpine_a",),
                base_summary.total_plots, base_summary.grand_score_dec,
                base_summary.reduction_digest, step1.weights.to_json(),
            )
            accum.accumulate(g1)
            rb = db.rollback_to_epoch(1, reason="fault_replay_check")
            restored_w = FeatureWeights.from_json(rb.restored_weights_json)
            accum.reset_to_checkpoint(restored_w, new_policy_version=rb.new_policy_version)
            guard.advance_policy_version(rb.new_policy_version)

            stale_accum_rejected = False
            try:
                accum.accumulate(g1)
            except PolicyVersionFenceError:
                stale_accum_rejected = True

            stale_frost_rejected = False
            try:
                guard.evaluate_shards(aligned_res.aligned, request_policy_version=1)
            except StaleFrostPolicyError:
                stale_frost_rejected = True

            stale_db_lock_rejected = False
            try:
                db.commit_batch("stale_writer", 1, "deadbeef", ("shard_alpine_a",), 1, "0.0", "deadbeef", restored_w.to_json())
            except OptimisticLockConflictError:
                stale_db_lock_rejected = True

            rollback_isolated = (
                accum.buffered_samples == 0
                and accum.active_policy_version == rb.new_policy_version
                and guard.active_policy_version == rb.new_policy_version
                and db.get_active_epoch().policy_version == rb.new_policy_version
            )
        finally:
            db.close()

        mem_report = self.probe_linear_memory()
        all_ok = (
            parity.all_passed and stale_accum_rejected and stale_frost_rejected
            and stale_db_lock_rejected and rollback_isolated and retraction_exact
            and mem_report.linear_memory_ok
        )
        return FaultReplayReport(
            parity, stale_accum_rejected, stale_frost_rejected, stale_db_lock_rejected,
            rollback_isolated, retraction_exact, mem_report, all_ok,
        )
