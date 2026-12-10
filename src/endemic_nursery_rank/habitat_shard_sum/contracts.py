"""Contracts for exact Decimal shard aggregation and canonical nursery plot reranking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardContribution:
    """Exact 30-digit decimal contribution for one active nursery plot."""

    shard_id: str
    plot_id: str
    taxon_code: str
    nursery_zone: str
    score_dec: str
    weight_dec: str
    weighted_score_dec: str
    digest: str

    def canonical_order_key(self) -> tuple[str, str, str, str]:
        return (self.taxon_code, self.nursery_zone, self.plot_id, self.shard_id)


@dataclass(frozen=True)
class ShardAggregate:
    """Reduced exact totals for one botanical microclimate shard."""

    shard_id: str
    active_count: int
    total_weighted_score_dec: str
    total_weight_dec: str
    weighted_mean_dec: str
    plot_ids: tuple[str, ...]
    canonical_hash: str


@dataclass(frozen=True)
class RankedPlotEntry:
    """One deterministically ranked ex-situ conservation nursery plot."""

    rank: int
    plot_id: str
    taxon_code: str
    nursery_zone: str
    shard_id: str
    score: float
    score_dec: str
    weight: float


@dataclass(frozen=True)
class HabitatReductionSummary:
    """Full order-invariant and batch-size-invariant nursery ranking reduction."""

    total_plots: int
    grand_score_dec: str
    grand_weight_dec: str
    weighted_mean_dec: str
    per_taxon_means: dict[str, str]
    per_zone_means: dict[str, str]
    shard_aggregates: tuple[ShardAggregate, ...]
    ranked_plots: tuple[RankedPlotEntry, ...]
    reduction_digest: str
