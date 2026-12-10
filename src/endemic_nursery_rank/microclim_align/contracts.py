"""Contracts for cancellation-safe microclimate trait alignment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShiftedMomentState:
    """Mergeable exact centered-moment accumulator anchored to a numeric offset."""

    trait_name: str
    count: int
    anchor_dec: str
    shifted_sum_dec: str
    centered_m2_dec: str
    min_dec: str
    max_dec: str


@dataclass(frozen=True)
class TraitBaseline:
    """Standardization statistics for a single botanical soil or climate trait."""

    trait_name: str
    count: int
    anchor_shift: float
    mean: float
    variance: float
    std_dev: float
    min_val: float
    max_val: float
    is_degenerate: bool


@dataclass(frozen=True)
class AlignedPlotVector:
    """Standardized nursery plot feature vector with freeze-safe confidence weight."""

    plot_id: str
    taxon_code: str
    nursery_zone: str
    shard_id: str
    z_soil_ph: float
    z_chill_hours: float
    z_canopy_ratio: float
    z_drainage_idx: float
    suitability_signal: float
    confidence_weight: float
    priority_weight: float
    frost_logit: float
    policy_version: int

    def trait_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.z_soil_ph,
            self.z_chill_hours,
            self.z_canopy_ratio,
            self.z_drainage_idx,
        )


@dataclass(frozen=True)
class MicroclimAlignReport:
    """Full alignment summary produced for an active nursery candidate window."""

    policy_version: int
    active_count: int
    baselines: dict[str, TraitBaseline]
    aligned: tuple[AlignedPlotVector, ...]
    empty_nursery_fallback: bool
