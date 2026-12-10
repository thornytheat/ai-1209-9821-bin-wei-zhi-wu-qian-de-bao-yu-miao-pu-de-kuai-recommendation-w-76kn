"""Causal survey-season intake, inactive mask exclusion, and canonical plot slicing."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import (
    IntakeSliceResult,
    IntakeWindowPolicy,
    MicroBatchSlice,
    PlotCandidate,
)


class PlotTaxonIntakeService:
    """Filters, masks, deduplicates, and canonically orders nursery plot candidates."""

    def __init__(self, default_policy_version: int = 1) -> None:
        if default_policy_version < 1:
            raise ValueError("default_policy_version must be >= 1")
        self._default_policy_version = default_policy_version

    @staticmethod
    def _has_finite_measurements(candidate: PlotCandidate) -> bool:
        metrics = (
            candidate.soil_ph,
            candidate.chill_hours,
            candidate.canopy_ratio,
            candidate.drainage_idx,
            candidate.frost_logit,
            candidate.priority_weight,
        )
        return all(math.isfinite(val) for val in metrics)

    @staticmethod
    def _is_masked(candidate: PlotCandidate, policy: IntakeWindowPolicy) -> bool:
        if policy.drop_fallow and candidate.is_fallow:
            return True
        if policy.drop_padding and candidate.is_padding:
            return True
        if policy.drop_sentinel and candidate.is_sentinel:
            return True
        if not PlotTaxonIntakeService._has_finite_measurements(candidate):
            return True
        if candidate.priority_weight <= policy.min_priority_weight:
            return True
        return False

    @staticmethod
    def _is_in_scope(candidate: PlotCandidate, policy: IntakeWindowPolicy) -> bool:
        if policy.allowed_zones and candidate.nursery_zone not in policy.allowed_zones:
            return False
        if policy.allowed_taxa and candidate.taxon_code not in policy.allowed_taxa:
            return False
        return True

    @staticmethod
    def _compute_digest(
        window_id: str,
        policy_version: int,
        accepted: Sequence[PlotCandidate],
    ) -> str:
        payload = {
            "window_id": window_id,
            "policy_version": policy_version,
            "plots": [
                {
                    "plot_id": item.plot_id,
                    "taxon_code": item.taxon_code,
                    "nursery_zone": item.nursery_zone,
                    "shard_id": item.shard_id,
                    "survey_ts": item.survey_ts,
                    "soil_ph": repr(item.soil_ph),
                    "chill_hours": repr(item.chill_hours),
                    "canopy_ratio": repr(item.canopy_ratio),
                    "drainage_idx": repr(item.drainage_idx),
                    "frost_logit": repr(item.frost_logit),
                    "priority_weight": repr(item.priority_weight),
                }
                for item in accepted
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def filter_and_canonicalize(
        self,
        candidates: Iterable[PlotCandidate],
        policy: IntakeWindowPolicy,
        window_id: str = "season_window_default",
        policy_version: int | None = None,
    ) -> IntakeSliceResult:
        """Apply causal cutoff, mask isolation, deduplication, and canonical ordering."""
        active_ver = self._default_policy_version if policy_version is None else policy_version
        if active_ver < 1:
            raise ValueError("policy_version must be >= 1")

        rejected_future: list[str] = []
        masked_inactive: list[str] = []
        out_of_scope: list[str] = []
        valid_pool: list[PlotCandidate] = []

        for item in candidates:
            if item.survey_ts > policy.season_cutoff_ts:
                rejected_future.append(item.plot_id)
                continue
            if self._is_masked(item, policy):
                masked_inactive.append(item.plot_id)
                continue
            if not self._is_in_scope(item, policy):
                out_of_scope.append(item.plot_id)
                continue
            valid_pool.append(item)

        valid_pool.sort(key=lambda item: item.canonical_key())
        deduped: list[PlotCandidate] = []
        duplicate_ids: list[str] = []
        seen_plot_ids: set[str] = set()

        for item in valid_pool:
            if item.plot_id in seen_plot_ids:
                duplicate_ids.append(item.plot_id)
                continue
            seen_plot_ids.add(item.plot_id)
            deduped.append(item)

        accepted_tuple = tuple(deduped)
        digest = self._compute_digest(window_id, active_ver, accepted_tuple)
        return IntakeSliceResult(
            window_id=window_id,
            policy_version=active_ver,
            accepted=accepted_tuple,
            rejected_future_ids=tuple(sorted(rejected_future)),
            masked_inactive_ids=tuple(sorted(masked_inactive)),
            out_of_scope_ids=tuple(sorted(out_of_scope)),
            duplicate_plot_ids=tuple(sorted(duplicate_ids)),
            canonical_digest=digest,
        )

    def slice_microbatches(
        self,
        accepted: Sequence[PlotCandidate],
        batch_size: int,
    ) -> tuple[MicroBatchSlice, ...]:
        """Split canonicalized nursery plots into deterministic micro-batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        ordered = tuple(sorted(accepted, key=lambda item: item.canonical_key()))
        if not ordered:
            return ()
        total_slices = (len(ordered) + batch_size - 1) // batch_size
        slices: list[MicroBatchSlice] = []
        for idx in range(total_slices):
            start = idx * batch_size
            chunk = ordered[start : start + batch_size]
            shard_ids = tuple(sorted({item.shard_id for item in chunk}))
            slices.append(
                MicroBatchSlice(
                    slice_index=idx,
                    total_slices=total_slices,
                    plots=chunk,
                    shard_ids=shard_ids,
                )
            )
        return tuple(slices)

    def partition_by_shard(
        self,
        accepted: Sequence[PlotCandidate],
    ) -> dict[str, tuple[PlotCandidate, ...]]:
        """Group active plots by shard ID in canonical key order."""
        grouped: dict[str, list[PlotCandidate]] = {}
        for item in sorted(accepted, key=lambda entry: entry.canonical_key()):
            grouped.setdefault(item.shard_id, []).append(item)
        return {
            shard_id: tuple(grouped[shard_id])
            for shard_id in sorted(grouped.keys())
        }

    def summarize_coverage(self, result: IntakeSliceResult) -> dict[str, object]:
        """Return structured counts of active taxa, zones, and masked rejections."""
        taxon_counts: dict[str, int] = {}
        zone_counts: dict[str, int] = {}
        for item in result.accepted:
            taxon_counts[item.taxon_code] = taxon_counts.get(item.taxon_code, 0) + 1
            zone_counts[item.nursery_zone] = zone_counts.get(item.nursery_zone, 0) + 1
        return {
            "window_id": result.window_id,
            "policy_version": result.policy_version,
            "accepted_count": len(result.accepted),
            "rejected_future_count": len(result.rejected_future_ids),
            "masked_inactive_count": len(result.masked_inactive_ids),
            "out_of_scope_count": len(result.out_of_scope_ids),
            "duplicate_count": len(result.duplicate_plot_ids),
            "taxon_counts": dict(sorted(taxon_counts.items())),
            "zone_counts": dict(sorted(zone_counts.items())),
            "canonical_digest": result.canonical_digest,
        }
