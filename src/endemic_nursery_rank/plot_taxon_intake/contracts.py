"""Data contracts for endangered flora nursery plot intake and causal slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PlotCandidate:
    """Single ex-situ nursery plot candidate for endangered flora siting."""

    plot_id: str
    taxon_code: str
    nursery_zone: str
    shard_id: str
    survey_ts: int
    soil_ph: float
    chill_hours: float
    canopy_ratio: float
    drainage_idx: float
    frost_logit: float
    priority_weight: float = 1.0
    is_fallow: bool = False
    is_padding: bool = False
    is_sentinel: bool = False

    def canonical_key(self) -> tuple[str, str, str, int, str]:
        return (
            self.taxon_code,
            self.nursery_zone,
            self.plot_id,
            self.survey_ts,
            self.shard_id,
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> PlotCandidate:
        return cls(
            plot_id=str(raw["plot_id"]),
            taxon_code=str(raw["taxon_code"]),
            nursery_zone=str(raw["nursery_zone"]),
            shard_id=str(raw.get("shard_id", "shard_default")),
            survey_ts=int(raw["survey_ts"]),
            soil_ph=float(raw["soil_ph"]),
            chill_hours=float(raw["chill_hours"]),
            canopy_ratio=float(raw["canopy_ratio"]),
            drainage_idx=float(raw["drainage_idx"]),
            frost_logit=float(raw.get("frost_logit", 0.0)),
            priority_weight=float(raw.get("priority_weight", 1.0)),
            is_fallow=bool(raw.get("is_fallow", False)),
            is_padding=bool(raw.get("is_padding", False)),
            is_sentinel=bool(raw.get("is_sentinel", False)),
        )


@dataclass(frozen=True)
class IntakeWindowPolicy:
    """Causal survey-season cutoff and inactive-plot mask filtering rules."""

    season_cutoff_ts: int
    allowed_zones: tuple[str, ...] = ()
    allowed_taxa: tuple[str, ...] = ()
    min_priority_weight: float = 0.0
    drop_fallow: bool = True
    drop_padding: bool = True
    drop_sentinel: bool = True


@dataclass(frozen=True)
class MicroBatchSlice:
    """One deterministic micro-batch slice produced from filtered nursery plots."""

    slice_index: int
    total_slices: int
    plots: tuple[PlotCandidate, ...]
    shard_ids: tuple[str, ...]


@dataclass(frozen=True)
class IntakeSliceResult:
    """Canonicalized intake output after causal cutoff and mask isolation."""

    window_id: str
    policy_version: int
    accepted: tuple[PlotCandidate, ...]
    rejected_future_ids: tuple[str, ...]
    masked_inactive_ids: tuple[str, ...]
    out_of_scope_ids: tuple[str, ...]
    duplicate_plot_ids: tuple[str, ...]
    canonical_digest: str
