"""Canonical 30-digit Decimal pairwise reduction across botanical microclimate shards."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from typing import Iterable, Mapping, Sequence

from endemic_nursery_rank.microclim_align.contracts import AlignedPlotVector

from .contracts import (
    HabitatReductionSummary,
    RankedPlotEntry,
    ShardAggregate,
    ShardContribution,
)

REDUCER_PRECISION = 30
QUANT_PATTERN = Decimal("1.000000000000000000")


class HabitatShardSumService:
    """Guarantees exact batch-size, order, shard, and padding parity via 30-digit Decimal."""

    def __init__(self, precision: int = REDUCER_PRECISION) -> None:
        if precision < 20:
            raise ValueError("precision must be >= 20")
        self._precision = precision

    def _quantize_str(self, value: Decimal) -> str:
        with localcontext() as ctx:
            needed = max(self._precision, abs(value.adjusted()) + 22)
            ctx.prec = needed
            normalized = value.quantize(QUANT_PATTERN)
            return format(normalized, "f")

    def _pairwise_decimal_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Reduce a sequence of Decimal values using a balanced pairwise binary tree."""
        if not values:
            return Decimal(0)
        with localcontext() as ctx:
            ctx.prec = self._precision
            layer = list(values)
            while len(layer) > 1:
                next_layer: list[Decimal] = []
                idx = 0
                limit = len(layer)
                while idx < limit:
                    if idx + 1 < limit:
                        next_layer.append(layer[idx] + layer[idx + 1])
                    else:
                        next_layer.append(layer[idx])
                    idx += 2
                layer = next_layer
            return layer[0]

    def build_contributions(
        self,
        aligned_vectors: Iterable[AlignedPlotVector],
        shard_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[ShardContribution, ...]:
        """Convert aligned plot vectors into exact 30-digit Decimal contributions."""
        items: list[ShardContribution] = []
        with localcontext() as ctx:
            ctx.prec = self._precision
            for vec in aligned_vectors:
                mult = 1.0
                if shard_multipliers is not None:
                    mult = float(shard_multipliers.get(vec.shard_id, 1.0))
                if mult <= 0.0:
                    continue
                score_d = Decimal(repr(vec.suitability_signal)) * Decimal(repr(mult))
                weight_d = Decimal(repr(vec.priority_weight)) * Decimal(repr(mult))
                if weight_d <= 0:
                    continue
                weighted_d = score_d * weight_d
                score_s = self._quantize_str(score_d)
                weight_s = self._quantize_str(weight_d)
                weighted_s = self._quantize_str(weighted_d)
                raw_digest = hashlib.sha256(
                    f"{vec.plot_id}|{vec.taxon_code}|{vec.nursery_zone}|{score_s}|{weight_s}".encode("utf-8")
                ).hexdigest()
                items.append(
                    ShardContribution(
                        shard_id=vec.shard_id,
                        plot_id=vec.plot_id,
                        taxon_code=vec.taxon_code,
                        nursery_zone=vec.nursery_zone,
                        score_dec=score_s,
                        weight_dec=weight_s,
                        weighted_score_dec=weighted_s,
                        digest=raw_digest,
                    )
                )
        items.sort(key=lambda entry: entry.canonical_order_key())
        return tuple(items)

    def aggregate_shard(
        self,
        shard_id: str,
        contributions: Sequence[ShardContribution],
    ) -> ShardAggregate:
        """Reduce all contributions belonging to one shard in canonical plot order."""
        ordered = sorted(
            (item for item in contributions if item.shard_id == shard_id),
            key=lambda entry: entry.canonical_order_key(),
        )
        if not ordered:
            empty_hash = hashlib.sha256(f"{shard_id}|empty".encode("utf-8")).hexdigest()
            return ShardAggregate(
                shard_id=shard_id,
                active_count=0,
                total_weighted_score_dec=self._quantize_str(Decimal(0)),
                total_weight_dec=self._quantize_str(Decimal(0)),
                weighted_mean_dec=self._quantize_str(Decimal(0)),
                plot_ids=(),
                canonical_hash=empty_hash,
            )
        with localcontext() as ctx:
            ctx.prec = self._precision
            total_ws = self._pairwise_decimal_sum(
                [Decimal(item.weighted_score_dec) for item in ordered]
            )
            total_w = self._pairwise_decimal_sum(
                [Decimal(item.weight_dec) for item in ordered]
            )
            mean_d = total_ws / total_w if total_w > 0 else Decimal(0)
            ws_s = self._quantize_str(total_ws)
            w_s = self._quantize_str(total_w)
            mean_s = self._quantize_str(mean_d)
            plot_ids = tuple(item.plot_id for item in ordered)
            hash_input = json.dumps(
                {
                    "shard_id": shard_id,
                    "plot_ids": plot_ids,
                    "total_weighted_score_dec": ws_s,
                    "total_weight_dec": w_s,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return ShardAggregate(
                shard_id=shard_id,
                active_count=len(ordered),
                total_weighted_score_dec=ws_s,
                total_weight_dec=w_s,
                weighted_mean_dec=mean_s,
                plot_ids=plot_ids,
                canonical_hash=hashlib.sha256(hash_input).hexdigest(),
            )

    def reduce_contributions(
        self,
        contributions: Iterable[ShardContribution],
    ) -> HabitatReductionSummary:
        """Perform canonical shard-independent exact reduction and deterministic reranking."""
        ordered = sorted(
            contributions,
            key=lambda entry: (entry.taxon_code, entry.nursery_zone, entry.plot_id),
        )
        if not ordered:
            zero_s = self._quantize_str(Decimal(0))
            empty_digest = hashlib.sha256(b"empty_nursery_reduction").hexdigest()
            return HabitatReductionSummary(
                total_plots=0,
                grand_score_dec=zero_s,
                grand_weight_dec=zero_s,
                weighted_mean_dec=zero_s,
                per_taxon_means={},
                per_zone_means={},
                shard_aggregates=(),
                ranked_plots=(),
                reduction_digest=empty_digest,
            )

        with localcontext() as ctx:
            ctx.prec = self._precision
            grand_ws = self._pairwise_decimal_sum(
                [Decimal(item.weighted_score_dec) for item in ordered]
            )
            grand_w = self._pairwise_decimal_sum(
                [Decimal(item.weight_dec) for item in ordered]
            )
            weighted_mean = grand_ws / grand_w if grand_w > 0 else Decimal(0)

            taxon_buckets: dict[str, list[ShardContribution]] = {}
            zone_buckets: dict[str, list[ShardContribution]] = {}
            shard_ids: set[str] = set()
            for item in ordered:
                taxon_buckets.setdefault(item.taxon_code, []).append(item)
                zone_buckets.setdefault(item.nursery_zone, []).append(item)
                shard_ids.add(item.shard_id)

            per_taxon: dict[str, str] = {}
            for taxon in sorted(taxon_buckets.keys()):
                bucket = taxon_buckets[taxon]
                t_ws = self._pairwise_decimal_sum([Decimal(i.weighted_score_dec) for i in bucket])
                t_w = self._pairwise_decimal_sum([Decimal(i.weight_dec) for i in bucket])
                per_taxon[taxon] = self._quantize_str(t_ws / t_w if t_w > 0 else Decimal(0))

            per_zone: dict[str, str] = {}
            for zone in sorted(zone_buckets.keys()):
                bucket = zone_buckets[zone]
                z_ws = self._pairwise_decimal_sum([Decimal(i.weighted_score_dec) for i in bucket])
                z_w = self._pairwise_decimal_sum([Decimal(i.weight_dec) for i in bucket])
                per_zone[zone] = self._quantize_str(z_ws / z_w if z_w > 0 else Decimal(0))

            shard_aggs = tuple(
                self.aggregate_shard(shard_id, ordered)
                for shard_id in sorted(shard_ids)
            )

            rank_sorted = sorted(
                ordered,
                key=lambda item: (
                    -Decimal(item.score_dec),
                    item.taxon_code,
                    item.nursery_zone,
                    item.plot_id,
                ),
            )
            ranked_entries = tuple(
                RankedPlotEntry(
                    rank=idx + 1,
                    plot_id=item.plot_id,
                    taxon_code=item.taxon_code,
                    nursery_zone=item.nursery_zone,
                    shard_id=item.shard_id,
                    score=float(Decimal(item.score_dec)),
                    score_dec=item.score_dec,
                    weight=float(Decimal(item.weight_dec)),
                )
                for idx, item in enumerate(rank_sorted)
            )

            grand_s = self._quantize_str(grand_ws)
            weight_s = self._quantize_str(grand_w)
            mean_s = self._quantize_str(weighted_mean)
            digest_payload = {
                "total_plots": len(ordered),
                "grand_score_dec": grand_s,
                "grand_weight_dec": weight_s,
                "weighted_mean_dec": mean_s,
                "per_taxon_means": per_taxon,
                "per_zone_means": per_zone,
                "ranked_order": [
                    [entry.plot_id, entry.score_dec] for entry in ranked_entries
                ],
            }
            reduction_digest = hashlib.sha256(
                json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

            return HabitatReductionSummary(
                total_plots=len(ordered),
                grand_score_dec=grand_s,
                grand_weight_dec=weight_s,
                weighted_mean_dec=mean_s,
                per_taxon_means=per_taxon,
                per_zone_means=per_zone,
                shard_aggregates=shard_aggs,
                ranked_plots=ranked_entries,
                reduction_digest=reduction_digest,
            )

    def retract_contributions(
        self,
        contributions: Sequence[ShardContribution],
        retracted_plot_ids: Iterable[str],
    ) -> HabitatReductionSummary:
        """Retract late or invalidated plot IDs and recompute exact residual reduction."""
        retracted_set = set(retracted_plot_ids)
        remaining = [
            item for item in contributions if item.plot_id not in retracted_set
        ]
        return self.reduce_contributions(remaining)
