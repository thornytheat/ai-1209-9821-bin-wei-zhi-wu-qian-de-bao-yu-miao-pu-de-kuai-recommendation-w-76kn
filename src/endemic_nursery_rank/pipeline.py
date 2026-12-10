"""End-to-end nursery plot ranking pipeline coordinating all seven domain services."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import threading
from typing import Any, Sequence

from endemic_nursery_rank.botanic_wal_db import (
    BotanicWalDbService,
    OptimisticLockConflictError,
)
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
        # The accumulator fence must follow the checkpoint's policy version (the epoch the
        # next write presents as expected), not the embedded gradient-tag inside weights_json.
        seeded_weights = FeatureWeights(
            active_weights.soil_ph_w,
            active_weights.chill_hours_w,
            active_weights.canopy_ratio_w,
            active_weights.drainage_idx_w,
            policy_version=active_epoch.policy_version,
            step_index=active_weights.step_index,
        )
        self._accum = SiteScoreAccumService(initial_weights=seeded_weights)
        self._frost = FrostRiskGuardService(
            FrostGuardPolicy(policy_version=active_epoch.policy_version)
        )
        # In-process contribution cache for same-process fast paths / defensive fallbacks.
        # Durable plot payloads in the ledger are the source of truth for retraction replay.
        self._commit_contributions: dict[str, tuple[ShardContribution, ...]] = {}
        # Serializes read-modify-write orchestration of commit/retract/rollback inside one
        # service process so concurrent reports are linearized with the published version.
        self._write_lock = threading.RLock()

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

    @staticmethod
    def _serialize_accepted_plots(accepted: Sequence[PlotCandidate]) -> tuple[str, str]:
        payload_json = json.dumps(
            [asdict(plot) for plot in accepted],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        return payload_json, digest

    def submit_batch(
        self,
        commit_key: str,
        candidates: Sequence[PlotCandidate],
        season_cutoff_ts: int,
        expected_policy_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Run full causal intake, alignment, frost guard, exact reduction, and WAL commit."""
        with self._write_lock:
            return self._submit_batch_locked(
                commit_key=commit_key,
                candidates=candidates,
                season_cutoff_ts=season_cutoff_ts,
                expected_policy_version=expected_policy_version,
                micro_batch_size=micro_batch_size,
            )

    def _submit_batch_locked(
        self,
        commit_key: str,
        candidates: Sequence[PlotCandidate],
        season_cutoff_ts: int,
        expected_policy_version: int | None,
        micro_batch_size: int,
    ) -> dict[str, Any]:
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
        plots_payload_json, plots_sha256 = self._serialize_accepted_plots(intake_res.accepted)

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
            plots_payload_json=plots_payload_json,
            micro_batch_size=micro_batch_size,
            season_cutoff_ts=season_cutoff_ts,
            plots_sha256=plots_sha256,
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

    def _replay_valid_batches(
        self,
        surviving_commits: Sequence[Any],
    ) -> "_RebuiltState":
        """Re-run the deterministic write path over exactly the surviving committed batches.

        Every surviving batch is replayed in ledger (epoch) order with its persisted canonical
        plots and micro-batch size, starting from the genesis weights/frost policy. The result
        is therefore byte-for-byte the state a service would have produced if the retracted
        batch had never been reported — including the weight step renumbering and the
        re-evaluated frost holds of later batches.
        """
        accum = SiteScoreAccumService()
        frost = FrostRiskGuardService(FrostGuardPolicy(policy_version=1))
        all_contribs: list[ShardContribution] = []
        hold_rows: list[tuple[str, Any]] = []
        quarantined: set[str] = set()
        attenuated: set[str] = set()
        final_weights: FeatureWeights | None = None

        for seq, commit in enumerate(surviving_commits):
            payload = self._db.load_commit_payload(commit.commit_key)
            req_ver = seq + 1
            if payload is None:
                # Defensive fallback for commits persisted outside the pipeline payload path:
                # reuse same-process contribution cache when available.
                cached = self._commit_contributions.get(commit.commit_key, ())
                all_contribs.extend(cached)
                continue

            plots = [PlotCandidate.from_mapping(row) for row in json.loads(payload.plots_json)]
            micro_batch_size = max(1, int(payload.micro_batch_size))
            slices = self._intake.slice_microbatches(plots, batch_size=micro_batch_size)
            slice_chunks = tuple(item.plots for item in slices)
            baselines = self._align.fit_baselines_from_slices(slice_chunks)

            aligned_report = self._align.align_plots(
                plots,
                policy_version=req_ver,
                baselines=baselines,
                trait_weights=accum.current_weights.as_tuple(),
            )
            decision = frost.evaluate_shards(
                aligned_report.aligned,
                request_policy_version=req_ver,
            )
            contribs = self._reducer.build_contributions(
                aligned_report.aligned,
                shard_multipliers=decision.shard_multipliers,
            )
            all_contribs.extend(contribs)

            # Replicate the exact per-micro-batch gradient accumulation + one flush per commit.
            accum.clear_buffer()
            cursor = 0
            for slice_item in slices:
                count = len(slice_item.plots)
                chunk_aligned = aligned_report.aligned[cursor : cursor + count]
                cursor += count
                grad = accum.compute_microbatch_gradient(
                    batch_key=f"replay#{commit.commit_key}#{slice_item.slice_index}",
                    aligned_plots=chunk_aligned,
                    policy_version=req_ver,
                )
                accum.accumulate(grad)
            step_res = accum.flush_step()
            final_weights = step_res.weights

            for assessment in decision.assessments:
                if assessment.status in ("quarantined", "attenuated"):
                    hold_rows.append((commit.commit_key, assessment))
                if assessment.status == "quarantined":
                    quarantined.add(assessment.shard_id)
                elif assessment.status == "attenuated":
                    attenuated.add(assessment.shard_id)

            # Mirror the post-commit policy fencing sync so the next batch sees req_ver+1.
            accum.reset_to_checkpoint(step_res.weights, new_policy_version=req_ver + 1)
            frost.advance_policy_version(req_ver + 1)

        summary = self._reducer.reduce_contributions(all_contribs)
        if final_weights is None:
            final_weights = FeatureWeights(0.30, 0.25, 0.20, 0.25, policy_version=1, step_index=0)
        return _RebuiltState(
            summary=summary,
            weights=final_weights,
            hold_rows=tuple(hold_rows),
            quarantined=tuple(sorted(quarantined)),
            attenuated=tuple(sorted(attenuated)),
        )

    def retract_batch(
        self,
        commit_key: str,
        expected_policy_version: int | None = None,
    ) -> dict[str, Any]:
        """Retract a late/invalid batch and rebuild the exact valid-only effective state.

        The reconciliation is a durable replay of every still-committed batch. A retry of the
        same key after a restart returns the immutable original receipt without adding a
        version; the publish transaction linearizes against concurrent commits.
        """
        with self._write_lock:
            active_epoch = self._db.get_active_epoch()
            req_ver = (
                active_epoch.policy_version
                if expected_policy_version is None
                else int(expected_policy_version)
            )

            target = self._db.get_commit(commit_key)
            if target is None:
                raise KeyError(f"Unknown commit_key={commit_key}")

            # Idempotent retry (including after a full service restart or a replayed HTTP
            # request carrying the original expected version): return the immutable original
            # reconciliation result verbatim and never allocate another epoch/version. This
            # mirrors commit replay, which also resolves a known key before the version fence.
            if target.status == "retracted":
                receipt = self._db.get_retraction_receipt(commit_key)
                if receipt is not None:
                    replay_result = dict(receipt.receipt)
                    replay_result["idempotent_replay"] = True
                    replay_result["status"] = "retracted"
                    return replay_result
                return self._legacy_retract_replay(commit_key, req_ver, active_epoch)

            # A fresh retraction still presents the optimistic lock against the active version.
            if req_ver != active_epoch.policy_version:
                raise OptimisticLockConflictError(
                    f"Retraction lock failed: expected={req_ver}, active={active_epoch.policy_version}"
                )

            # Effective valid set at this linearization point: all committed batches in ledger
            # order except the target. Commits that already reached the ledger are included;
            # the write lock serializes in-process reports so nothing can slip past the plan.
            surviving = [
                record
                for record in self._db.list_commits(include_inactive=False)
                if record.commit_key != commit_key
            ]
            rebuilt = self._replay_valid_batches(surviving)

            new_policy_version = req_ver + 1
            checkpoint_weights = FeatureWeights(
                rebuilt.weights.soil_ph_w,
                rebuilt.weights.chill_hours_w,
                rebuilt.weights.canopy_ratio_w,
                rebuilt.weights.drainage_idx_w,
                policy_version=new_policy_version,
                step_index=rebuilt.weights.step_index,
            )
            result: dict[str, Any] = {
                "commit_key": commit_key,
                "epoch_id": None,
                "policy_version": new_policy_version,
                "idempotent_replay": False,
                "status": "retracted",
                "reconciled_grand_score_dec": rebuilt.summary.grand_score_dec,
                "reconciled_digest": rebuilt.summary.reduction_digest,
                "remaining_plots": rebuilt.summary.total_plots,
                "grand_score_dec": rebuilt.summary.grand_score_dec,
                "weighted_mean_dec": rebuilt.summary.weighted_mean_dec,
                "reduction_digest": rebuilt.summary.reduction_digest,
                "top_ranked": [asdict(entry) for entry in rebuilt.summary.ranked_plots[:5]],
                "ranked_plots": [asdict(entry) for entry in rebuilt.summary.ranked_plots],
                "weights": asdict(checkpoint_weights),
                "quarantined_shards": list(rebuilt.quarantined),
                "attenuated_shards": list(rebuilt.attenuated),
                "replayed_commit_keys": [record.commit_key for record in surviving],
            }

            outcome = self._db.publish_retraction(
                commit_key=commit_key,
                expected_policy_version=req_ver,
                reconciled_score_dec=rebuilt.summary.grand_score_dec,
                reconciled_digest=rebuilt.summary.reduction_digest,
                reconciled_weights_json=checkpoint_weights.to_json(),
                receipt_payload=result,
                assessments=rebuilt.hold_rows,
            )

            if outcome.idempotent_replay:
                # A concurrent caller/process won the same retraction; return its receipt.
                receipt = self._db.get_retraction_receipt(commit_key)
                if receipt is not None:
                    replay_result = dict(receipt.receipt)
                    replay_result["idempotent_replay"] = True
                    replay_result["status"] = "retracted"
                    return replay_result
                result["epoch_id"] = outcome.epoch_id
                result["policy_version"] = outcome.policy_version
                result["idempotent_replay"] = True
                return result

            self._commit_contributions.pop(commit_key, None)
            self._sync_policy_version(outcome.policy_version, checkpoint_weights)
            result["epoch_id"] = outcome.epoch_id
            result["policy_version"] = outcome.policy_version
            result["weights"] = asdict(self._accum.current_weights)
            return result

    def _legacy_retract_replay(
        self,
        commit_key: str,
        req_ver: int,
        active_epoch: Any,
    ) -> dict[str, Any]:
        """Fallback for retractions published before receipt rows existed (DB-direct path)."""
        outcome = self._db.retract_commit(
            commit_key=commit_key,
            expected_policy_version=req_ver,
            reconciled_score_dec=active_epoch.grand_score_dec,
            reconciled_digest=active_epoch.reduction_digest,
            reconciled_weights_json=active_epoch.weights_json,
        )
        return {
            "commit_key": outcome.commit_key,
            "epoch_id": outcome.epoch_id,
            "policy_version": outcome.policy_version,
            "idempotent_replay": True,
            "status": outcome.status,
            "reconciled_grand_score_dec": active_epoch.grand_score_dec,
            "reconciled_digest": active_epoch.reduction_digest,
            "remaining_plots": None,
            "top_ranked": [],
            "ranked_plots": [],
            "weights": {},
            "quarantined_shards": [],
            "attenuated_shards": [],
        }

    def rollback_epoch(self, target_epoch_id: int, reason: str = "api_rollback") -> dict[str, Any]:
        """Roll back ledger to target_epoch_id and isolate downstream accumulators and frost guard."""
        with self._write_lock:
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

    def rebuild_effective_state(self) -> dict[str, Any]:
        """Replay every currently committed batch into the global valid-state recommendation.

        Read-only diagnostic used by concurrency/consistency checks and operators.
        """
        with self._write_lock:
            committed = self._db.list_commits(include_inactive=False)
            rebuilt = self._replay_valid_batches(committed)
            return {
                "commit_keys": [record.commit_key for record in committed],
                "total_plots": rebuilt.summary.total_plots,
                "grand_score_dec": rebuilt.summary.grand_score_dec,
                "weighted_mean_dec": rebuilt.summary.weighted_mean_dec,
                "reduction_digest": rebuilt.summary.reduction_digest,
                "top_ranked": [asdict(entry) for entry in rebuilt.summary.ranked_plots[:10]],
                "ranked_plots": [asdict(entry) for entry in rebuilt.summary.ranked_plots],
                "weights": asdict(rebuilt.weights),
                "quarantined_shards": list(rebuilt.quarantined),
                "attenuated_shards": list(rebuilt.attenuated),
                "holds": [
                    {
                        "commit_key": source_key,
                        "shard_id": assessment.shard_id,
                        "severity": assessment.status,
                        "reason": assessment.reason,
                    }
                    for source_key, assessment in rebuilt.hold_rows
                ],
            }

    def get_epochs_snapshot(self) -> dict[str, Any]:
        """Return active epoch, checkpoint history, commits, and active frost holds."""
        active = self._db.get_active_epoch()
        return {
            "active_epoch": asdict(active),
            "active_weights": json.loads(active.weights_json),
            "epochs": [asdict(item) for item in self._db.list_epochs()],
            "commits": [asdict(item) for item in self._db.list_commits()],
            "active_holds": [asdict(item) for item in self._db.list_active_holds()],
            "retraction_receipts": list(self._db.list_retraction_receipts()),
        }


class _RebuiltState:
    """Result of replaying the surviving committed batches."""

    __slots__ = ("summary", "weights", "hold_rows", "quarantined", "attenuated")

    def __init__(
        self,
        summary: Any,
        weights: FeatureWeights,
        hold_rows: tuple[tuple[str, Any], ...],
        quarantined: tuple[str, ...],
        attenuated: tuple[str, ...],
    ) -> None:
        self.summary = summary
        self.weights = weights
        self.hold_rows = hold_rows
        self.quarantined = quarantined
        self.attenuated = attenuated
