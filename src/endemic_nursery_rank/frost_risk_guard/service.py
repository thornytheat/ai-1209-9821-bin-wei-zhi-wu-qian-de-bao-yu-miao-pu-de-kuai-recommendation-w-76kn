"""Frost-pocket/pathogen outlier shard attenuation, quarantine, and extreme-logit weighting."""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from endemic_nursery_rank.microclim_align.contracts import AlignedPlotVector

from .contracts import (
    FrostGuardDecision,
    FrostGuardPolicy,
    NormalizedShardWeight,
    ShardRiskAssessment,
    StaleFrostPolicyError,
)


class FrostRiskGuardService:
    """Arbitrates outlier botanical shards and normalizes extreme freeze-risk logits safely."""

    def __init__(self, policy: FrostGuardPolicy | None = None) -> None:
        self._policy = FrostGuardPolicy() if policy is None else policy
        if self._policy.policy_version < 1:
            raise ValueError("policy_version must be >= 1")
        if not (0.0 < self._policy.attenuation_factor <= 1.0):
            raise ValueError("attenuation_factor must be in (0, 1]")

    @property
    def active_policy(self) -> FrostGuardPolicy:
        return self._policy

    @property
    def active_policy_version(self) -> int:
        return self._policy.policy_version

    def advance_policy_version(self, new_policy_version: int) -> FrostGuardPolicy:
        """Bump active policy version after rollback or retraction to reject stale requests."""
        if new_policy_version <= self._policy.policy_version:
            raise ValueError("new_policy_version must strictly increase")
        self._policy = FrostGuardPolicy(
            policy_version=new_policy_version,
            attenuate_z_threshold=self._policy.attenuate_z_threshold,
            quarantine_z_threshold=self._policy.quarantine_z_threshold,
            quarantine_logit_floor=self._policy.quarantine_logit_floor,
            quarantine_logit_ceil=self._policy.quarantine_logit_ceil,
            attenuation_factor=self._policy.attenuation_factor,
            min_scale_floor=self._policy.min_scale_floor,
        )
        return self._policy

    @staticmethod
    def normalize_extreme_logits(
        shard_logits: Mapping[str, float],
        quarantined: set[str] | None = None,
    ) -> tuple[NormalizedShardWeight, ...]:
        """Normalize arbitrary extreme shard logits stably in shifted log-domain."""
        quarantined_set = set() if quarantined is None else quarantined
        ordered_ids = sorted(shard_logits.keys())
        if not ordered_ids:
            return ()

        active_pairs: list[tuple[str, float]] = []
        for sid in ordered_ids:
            val = float(shard_logits[sid])
            if sid in quarantined_set or not math.isfinite(val):
                continue
            active_pairs.append((sid, val))

        if not active_pairs:
            return tuple(
                NormalizedShardWeight(
                    shard_id=sid,
                    raw_logit=float(shard_logits[sid]),
                    norm_weight=0.0,
                    log_weight=float("-inf"),
                    status="quarantined",
                )
                for sid in ordered_ids
            )

        max_logit = max(val for _, val in active_pairs)
        shifted_exps: dict[str, float] = {}
        exp_sum = 0.0
        for sid, val in active_pairs:
            delta = val - max_logit
            term = 0.0 if delta < -745.0 else math.exp(delta)
            shifted_exps[sid] = term
            exp_sum += term

        log_norm = max_logit + math.log(exp_sum) if exp_sum > 0.0 else max_logit
        results: list[NormalizedShardWeight] = []
        for sid in ordered_ids:
            raw_val = float(shard_logits[sid])
            if sid not in shifted_exps:
                results.append(
                    NormalizedShardWeight(
                        shard_id=sid,
                        raw_logit=raw_val,
                        norm_weight=0.0,
                        log_weight=float("-inf"),
                        status="quarantined",
                    )
                )
                continue
            log_w = raw_val - log_norm
            norm_w = shifted_exps[sid] / exp_sum if exp_sum > 0.0 else 0.0
            results.append(
                NormalizedShardWeight(
                    shard_id=sid,
                    raw_logit=raw_val,
                    norm_weight=norm_w,
                    log_weight=log_w,
                    status="active",
                )
            )
        return tuple(results)

    def evaluate_shards(
        self,
        aligned_vectors: Sequence[AlignedPlotVector],
        request_policy_version: int,
    ) -> FrostGuardDecision:
        """Assess frost-pocket/pathogen anomalies across shards and compute safe weights."""
        if request_policy_version != self._policy.policy_version:
            raise StaleFrostPolicyError(
                f"Frost risk policy mismatch: request={request_policy_version}, "
                f"active={self._policy.policy_version}"
            )
        if not aligned_vectors:
            return FrostGuardDecision(
                policy_version=self._policy.policy_version,
                assessments=(),
                weights=(),
                shard_multipliers={},
                quarantined_shards=(),
                attenuated_shards=(),
                weight_sum=0.0,
            )

        grouped: dict[str, list[AlignedPlotVector]] = {}
        for vec in aligned_vectors:
            grouped.setdefault(vec.shard_id, []).append(vec)

        shard_ids = sorted(grouped.keys())
        shard_medians: dict[str, float] = {}
        shard_logits: dict[str, float] = {}
        for sid in shard_ids:
            rows = grouped[sid]
            shard_medians[sid] = float(median(item.suitability_signal for item in rows))
            shard_logits[sid] = sum(item.frost_logit for item in rows) / len(rows)

        global_med = float(median(shard_medians.values()))
        abs_devs = [abs(val - global_med) for val in shard_medians.values()]
        mad = float(median(abs_devs)) if abs_devs else 0.0
        robust_scale = max(1.4826 * mad, self._policy.min_scale_floor)

        assessments: list[ShardRiskAssessment] = []
        multipliers: dict[str, float] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []

        for sid in shard_ids:
            med_sig = shard_medians[sid]
            mean_logit = shard_logits[sid]
            dev_ratio = (
                abs(med_sig - global_med) / robust_scale
                if len(shard_ids) >= 3 and mad > 0.0
                else 0.0
            )
            if (
                mean_logit <= self._policy.quarantine_logit_floor
                or mean_logit >= self._policy.quarantine_logit_ceil
                or dev_ratio >= self._policy.quarantine_z_threshold
            ):
                status = "quarantined"
                mult = 0.0
                reason = (
                    "extreme_frost_or_pathogen_logit"
                    if (
                        mean_logit <= self._policy.quarantine_logit_floor
                        or mean_logit >= self._policy.quarantine_logit_ceil
                    )
                    else "severe_shard_signal_outlier"
                )
                quarantined.append(sid)
            elif dev_ratio >= self._policy.attenuate_z_threshold:
                status = "attenuated"
                mult = self._policy.attenuation_factor
                reason = "moderate_microclimate_drift"
                attenuated.append(sid)
            else:
                status = "healthy"
                mult = 1.0
                reason = "within_nursery_tolerance"

            multipliers[sid] = mult
            assessments.append(
                ShardRiskAssessment(
                    shard_id=sid,
                    plot_count=len(grouped[sid]),
                    median_signal=med_sig,
                    mean_frost_logit=mean_logit,
                    robust_deviation=dev_ratio,
                    status=status,
                    applied_multiplier=mult,
                    reason=reason,
                )
            )

        norm_weights = self.normalize_extreme_logits(shard_logits, set(quarantined))
        weight_sum = sum(entry.norm_weight for entry in norm_weights)
        return FrostGuardDecision(
            policy_version=self._policy.policy_version,
            assessments=tuple(assessments),
            weights=norm_weights,
            shard_multipliers=multipliers,
            quarantined_shards=tuple(quarantined),
            attenuated_shards=tuple(attenuated),
            weight_sum=weight_sum,
        )
