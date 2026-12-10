"""Contracts for micro-batch nursery suitability ranking weight accumulation."""

from __future__ import annotations

from dataclasses import dataclass
import json


class PolicyVersionFenceError(RuntimeError):
    """Raised when a micro-batch gradient carries a stale or mismatched policy version."""


@dataclass(frozen=True)
class FeatureWeights:
    """Habitat suitability ranking weights for the four microclimate traits."""

    soil_ph_w: float
    chill_hours_w: float
    canopy_ratio_w: float
    drainage_idx_w: float
    policy_version: int
    step_index: int

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.soil_ph_w,
            self.chill_hours_w,
            self.canopy_ratio_w,
            self.drainage_idx_w,
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "soil_ph_w": self.soil_ph_w,
                "chill_hours_w": self.chill_hours_w,
                "canopy_ratio_w": self.canopy_ratio_w,
                "drainage_idx_w": self.drainage_idx_w,
                "policy_version": self.policy_version,
                "step_index": self.step_index,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, payload: str) -> FeatureWeights:
        data = json.loads(payload)
        return cls(
            soil_ph_w=float(data["soil_ph_w"]),
            chill_hours_w=float(data["chill_hours_w"]),
            canopy_ratio_w=float(data["canopy_ratio_w"]),
            drainage_idx_w=float(data["drainage_idx_w"]),
            policy_version=int(data["policy_version"]),
            step_index=int(data["step_index"]),
        )


@dataclass(frozen=True)
class MicroBatchGrad:
    """Summed per-sample suitability ranking gradients for one micro-batch."""

    batch_key: str
    policy_version: int
    sample_count: int
    grad_sum_vec: tuple[float, float, float, float]
    shard_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AccumConfig:
    """Hyperparameters for micro-batch gradient accumulation and season decay."""

    base_lr: float = 0.05
    max_l2_norm: float = 1.5
    season_decay: float = 0.92
    min_lr: float = 1e-4
    weight_floor: float = 0.05
    weight_ceil: float = 0.85


@dataclass(frozen=True)
class AccumStepResult:
    """Outcome of flushing accumulated micro-batch gradients into habitat weights."""

    policy_version: int
    step_index: int
    accumulated_samples: int
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    effective_lr: float
    weights: FeatureWeights
