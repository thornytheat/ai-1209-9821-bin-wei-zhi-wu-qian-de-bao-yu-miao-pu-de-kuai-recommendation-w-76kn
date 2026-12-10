"""Contracts for outlier frost-shard quarantine and overflow-safe logit weighting."""

from __future__ import annotations

from dataclasses import dataclass


class StaleFrostPolicyError(RuntimeError):
    """Raised when shard risk evaluation references an outdated frost policy version."""


@dataclass(frozen=True)
class FrostGuardPolicy:
    """Thresholds governing frost-pocket attenuation, quarantine, and policy fencing."""

    policy_version: int = 1
    attenuate_z_threshold: float = 2.5
    quarantine_z_threshold: float = 4.5
    quarantine_logit_floor: float = -25.0
    quarantine_logit_ceil: float = 500.0
    attenuation_factor: float = 0.25
    min_scale_floor: float = 1e-6


@dataclass(frozen=True)
class ShardRiskAssessment:
    """Risk verdict for one botanical microclimate shard."""

    shard_id: str
    plot_count: int
    median_signal: float
    mean_frost_logit: float
    robust_deviation: float
    status: str
    applied_multiplier: float
    reason: str


@dataclass(frozen=True)
class NormalizedShardWeight:
    """Overflow/underflow-safe normalized shard weight derived from extreme logits."""

    shard_id: str
    raw_logit: float
    norm_weight: float
    log_weight: float
    status: str


@dataclass(frozen=True)
class FrostGuardDecision:
    """Combined shard quarantine, attenuation, and normalized weighting output."""

    policy_version: int
    assessments: tuple[ShardRiskAssessment, ...]
    weights: tuple[NormalizedShardWeight, ...]
    shard_multipliers: dict[str, float]
    quarantined_shards: tuple[str, ...]
    attenuated_shards: tuple[str, ...]
    weight_sum: float
