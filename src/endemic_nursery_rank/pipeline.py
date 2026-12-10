"""End-to-end nursery plot ranking pipeline coordinating all seven domain services."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from typing import Any, Sequence

from endemic_nursery_rank.botanic_wal_db import BotanicWalDbService
from endemic_nursery_rank.frost_risk_guard import FrostGuardPolicy, FrostRiskGuardService
from endemic_nursery_rank.habitat_shard_sum import HabitatShardSumService, ShardContribution
from endemic_nursery_rank.microclim_align import MicroclimAlignService
from endemic_nursery_rank.plot_taxon_intake import (
    IntakeWindowPolicy,
    PlotCandidate,
    PlotTaxonIntakeService,
)
from endemic_nursery_rank.site_score_accum import FeatureWeights, SiteScoreAccumService


class NurseryRankPipeline:
    """Coordinates intake, microclimate alignment, frost guard, exact reduction, and WAL ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._intake = PlotTaxonIntakeService()
        self._align = MicroclimAlignService()
        self._reducer = HabitatShardSumService()
        self._db = BotanicWalDbService(db_path=db_path)

        active_epoch = self._db.get_active_epoch()
        active_weights = FeatureWeights.from_json(active_epoch.weights_json)
        self._accum = SiteScoreAccumService(initial_weights=active_weights)
        self._frost = FrostRiskGuardService(
            FrostGuardPolicy(policy_version=active_epoch.policy_version)
        )
        self._commit_contributions: dict[str, tuple[ShardContribution, ...]] = {}

    @property
    def db(self) -> BotanicWalDbService:
        return self._db

    @property
    def active_policy_version(self) -> int:
        return self._db.get_active_epoch().policy_version

    def close(self) -> None:
        self._db.close()

    def _sync_policy_version(self, target_version: int, weights: FeatureWeights) -> None:
        if target_version > self._accum.active_policy_version:
            self._accum.reset_to_checkpoint(weights, new_policy_version=target_version)
        if target_version > self._frost.active_policy_version:
            self._frost.advance_policy_version(target_version)

    def submit_batch(
        self,
        commit_key: str,
        candidates: Sequence[PlotCandidate],
        season_cutoff_ts: int,
        expected_policy_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Run full causal intake, alignment, frost guard, exact reduction, and WAL commit."""
        active_epoch = self._db.get_active_epoch()
        req_ver = (
            active_epoch.policy_version
            if expected_policy_version is None
            else int(expected_policy_version)
        )
        policy = IntakeWindowPolicy(season_cutoff_ts=season_cutoff_ts)
        intake_res = self._intake.filter_and_canonicalize(
            candidates,
            policy=policy,
            window_id=commit_key,
            policy_version=req_ver,
        )
        slices = self._intake.slice_microbatches(intake_res.accepted, batch_size=micro_batch_size)
        slice_chunks = tuple(item.plots for item in slices)
        baselines = self._align.fit_baselines_from_slices(slice_chunks)

        aligned_all = self._align.align_plots(
            intake_res.accepted,
            policy_version=req_ver,
            baselines=baselines,
            trait_weights=self._accum.current_weights.as_tuple(),
        )
        frost_decision = self._frost.evaluate_shards(
            aligned_res := aligned_all.aligned,
            request_policy_version=req_ver,
        )
        contribs = self._reducer.build_contributions(
            aligned_res,
            shard_multipliers=frost_decision.shard_multipliers,
        )
        summary = self._reducer.reduce_contributions(contribs)

        # Accumulate across micro-batches under active policy fence
        self._accum.clear_buffer()
        for idx, chunk in enumerate(slice_chunks):
            part_aligned = self._align.align_plots(
                chunk,
                policy_version=req_ver,
                baselines=baselines,
                trait_weights=self._accum.current_weights.as_tuple(),
            )
            grad = self._accum.compute_microbatch_gradient(
                batch_key=f"{commit_key}#{idx}",
                aligned_plots=part_aligned.aligned,
                policy_version=req_ver,
            )
            self._accum.accumulate(grad)

        step_res = self._accum.flush_step()
        payload_hash = hashlib.sha256(
            json.dumps(
                {
                    "intake_digest": intake_res.canonical_digest,
                    "reduction_digest": summary.reduction_digest,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        shard_ids = tuple(sorted({item.shard_id for item in intake_res.accepted}))
        outcome = self._db.commit_batch(
            commit_key=commit_key,
            expected_policy_version=req_ver,
            payload_hash=payload_hash,
            shard_ids=shard_ids,
            plot_count=summary.total_plots,
            grand_score_dec=summary.grand_score_dec,
            reduction_digest=summary.reduction_digest,
            weights_json=step_res.weights.to_json(),
            assessments=frost_decision.assessments,
        )

        if not outcome.idempotent_replay:
            self._commit_contributions[commit_key] = contribs
            self._sync_policy_version(outcome.policy_version, step_res.weights)

        return {
            "commit_key": outcome.commit_key,
            "epoch_id": outcome.epoch_id,
            "policy_version": outcome.policy_version,
            "idempotent_replay": outcome.idempotent_replay,
            "status": outcome.status,
            "accepted_count": len(intake_res.accepted),
            "rejected_future_ids": list(intake_res.rejected_future_ids),
            "masked_inactive_ids": list(intake_res.masked_inactive_ids),
            "quarantined_shards": list(frost_decision.quarantined_shards),
            "attenuated_shards": list(frost_decision.attenuated_shards),
            "grand_score_dec": summary.grand_score_dec,
            "weighted_mean_dec": summary.weighted_mean_dec,
            "reduction_digest": summary.reduction_digest,
            "top_ranked": [asdict(entry) for entry in summary.ranked_plots[:5]],
            "weights": asdict(self._accum.current_weights),
        }

    def retract_batch(
        self,
        commit_key: str,
        expected_policy_version: int | None = None,
    ) -> dict[str, Any]:
        """Retract a previously committed late batch and reconcile exact residual totals."""
        active_epoch = self._db.get_active_epoch()
        req_ver = (
            active_epoch.policy_version
            if expected_policy_version is None
            else int(expected_policy_version)
        )
        retracted_ids = {
            item.plot_id for item in self._commit_contributions.get(commit_key, ())
        }
        remaining_contribs: list[ShardContribution] = []
        for key, items in self._commit_contributions.items():
            if key == commit_key:
                continue
            remaining_contribs.extend(items)
        reconciled = self._reducer.retract_contributions(remaining_contribs, retracted_ids)

        outcome = self._db.retract_commit(
            commit_key=commit_key,
            expected_policy_version=req_ver,
            reconciled_score_dec=reconciled.grand_score_dec,
            reconciled_digest=reconciled.reduction_digest,
            reconciled_weights_json=self._accum.current_weights.to_json(),
        )
        if not outcome.idempotent_replay:
            self._commit_contributions.pop(commit_key, None)
            self._sync_policy_version(outcome.policy_version, self._accum.current_weights)

        return {
            "commit_key": outcome.commit_key,
            "epoch_id": outcome.epoch_id,
            "policy_version": outcome.policy_version,
            "idempotent_replay": outcome.idempotent_replay,
            "status": outcome.status,
            "reconciled_grand_score_dec": reconciled.grand_score_dec,
            "reconciled_digest": reconciled.reduction_digest,
            "remaining_plots": reconciled.total_plots,
        }

    def rollback_epoch(self, target_epoch_id: int, reason: str = "api_rollback") -> dict[str, Any]:
        """Roll back ledger to target_epoch_id and isolate downstream accumulators and frost guard."""
        rb = self._db.rollback_to_epoch(target_epoch_id=target_epoch_id, reason=reason)
        restored_w = FeatureWeights.from_json(rb.restored_weights_json)
        self._sync_policy_version(rb.new_policy_version, restored_w)
        for inv_key in rb.invalidated_commit_keys:
            self._commit_contributions.pop(inv_key, None)
        return {
            "rolled_back_from_epoch": rb.rolled_back_from_epoch,
            "restored_epoch_id": rb.restored_epoch_id,
            "target_epoch_id": rb.target_epoch_id,
            "new_policy_version": rb.new_policy_version,
            "invalidated_commit_keys": list(rb.invalidated_commit_keys),
            "released_hold_ids": list(rb.released_hold_ids),
            "weights": asdict(self._accum.current_weights),
        }

    def get_epochs_snapshot(self) -> dict[str, Any]:
        """Return active epoch, checkpoint history, commits, and active frost holds."""
        active = self._db.get_active_epoch()
        return {
            "active_epoch": asdict(active),
            "epochs": [asdict(item) for item in self._db.list_epochs()],
            "commits": [asdict(item) for item in self._db.list_commits()],
            "active_holds": [asdict(item) for item in self._db.list_active_holds()],
        }
