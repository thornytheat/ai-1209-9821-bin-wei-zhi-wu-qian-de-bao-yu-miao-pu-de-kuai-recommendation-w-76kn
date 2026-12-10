"""Offset-shifted centered standardization and extreme freeze-risk confidence scoring."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from endemic_nursery_rank.plot_taxon_intake.contracts import PlotCandidate

from .contracts import (
    AlignedPlotVector,
    MicroclimAlignReport,
    ShiftedMomentState,
    TraitBaseline,
)

TRAIT_NAMES: tuple[str, ...] = (
    "soil_ph",
    "chill_hours",
    "canopy_ratio",
    "drainage_idx",
)
DECIMAL_PRECISION = 30
DEFAULT_TRAIT_WEIGHTS: tuple[float, float, float, float] = (0.30, 0.25, 0.20, 0.25)


class MicroclimAlignService:
    """Computes cancellation-safe baselines and freeze-safe aligned nursery vectors."""

    def __init__(
        self,
        variance_eps: float = 1e-12,
        trait_weights: tuple[float, float, float, float] = DEFAULT_TRAIT_WEIGHTS,
        min_confidence: float = 1e-4,
    ) -> None:
        if variance_eps < 0.0:
            raise ValueError("variance_eps must be non-negative")
        if len(trait_weights) != 4:
            raise ValueError("trait_weights must have length 4")
        self._variance_eps = variance_eps
        self._trait_weights = trait_weights
        self._min_confidence = min_confidence

    @staticmethod
    def _to_dec(value: float) -> Decimal:
        return Decimal(repr(float(value)))

    @staticmethod
    def safe_freeze_confidence(frost_logit: float, min_confidence: float = 1e-4) -> float:
        """Compute bounded logistic confidence weight without exponential overflow."""
        if not math.isfinite(frost_logit):
            return min_confidence
        clamped = max(-500.0, min(500.0, frost_logit))
        if clamped >= 0.0:
            exp_neg = math.exp(-clamped)
            prob = 1.0 / (1.0 + exp_neg)
        else:
            exp_pos = math.exp(clamped)
            prob = exp_pos / (1.0 + exp_pos)
        return max(min_confidence, min(1.0, prob))

    def compute_moment_state(
        self,
        trait_name: str,
        values: Sequence[float],
    ) -> ShiftedMomentState:
        """Build an exact offset-shifted centered-moment state for one trait slice."""
        if not values:
            return ShiftedMomentState(
                trait_name=trait_name,
                count=0,
                anchor_dec="0",
                shifted_sum_dec="0",
                centered_m2_dec="0",
                min_dec="0",
                max_dec="0",
            )
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            dec_vals = [self._to_dec(v) for v in values]
            anchor = min(dec_vals)
            shifted = [v - anchor for v in dec_vals]
            count = len(shifted)
            shifted_sum = sum(shifted, Decimal(0))
            shifted_mean = shifted_sum / Decimal(count)
            m2 = sum((s - shifted_mean) * (s - shifted_mean) for s in shifted)
            return ShiftedMomentState(
                trait_name=trait_name,
                count=count,
                anchor_dec=str(anchor),
                shifted_sum_dec=str(shifted_sum),
                centered_m2_dec=str(m2),
                min_dec=str(min(dec_vals)),
                max_dec=str(max(dec_vals)),
            )

    def merge_moment_states(
        self,
        left: ShiftedMomentState,
        right: ShiftedMomentState,
    ) -> ShiftedMomentState:
        """Combine two offset-shifted moment states exactly without cancellation."""
        if left.trait_name != right.trait_name:
            raise ValueError("Cannot merge moment states from different traits")
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            n_a = Decimal(left.count)
            n_b = Decimal(right.count)
            n_total = n_a + n_b

            anchor_a = Decimal(left.anchor_dec)
            anchor_b = Decimal(right.anchor_dec)
            common_anchor = min(anchor_a, anchor_b)

            shift_a = anchor_a - common_anchor
            shift_b = anchor_b - common_anchor

            sum_a = Decimal(left.shifted_sum_dec) + n_a * shift_a
            sum_b = Decimal(right.shifted_sum_dec) + n_b * shift_b
            mean_a = sum_a / n_a
            mean_b = sum_b / n_b
            delta = mean_b - mean_a

            m2_combined = (
                Decimal(left.centered_m2_dec)
                + Decimal(right.centered_m2_dec)
                + delta * delta * (n_a * n_b / n_total)
            )
            min_v = min(Decimal(left.min_dec), Decimal(right.min_dec))
            max_v = max(Decimal(left.max_dec), Decimal(right.max_dec))
            return ShiftedMomentState(
                trait_name=left.trait_name,
                count=left.count + right.count,
                anchor_dec=str(common_anchor),
                shifted_sum_dec=str(sum_a + sum_b),
                centered_m2_dec=str(m2_combined),
                min_dec=str(min_v),
                max_dec=str(max_v),
            )

    def finalize_baseline(self, state: ShiftedMomentState) -> TraitBaseline:
        """Convert an exact moment state into a guarded standardization baseline."""
        if state.count == 0:
            return TraitBaseline(
                trait_name=state.trait_name,
                count=0,
                anchor_shift=0.0,
                mean=0.0,
                variance=0.0,
                std_dev=0.0,
                min_val=0.0,
                max_val=0.0,
                is_degenerate=True,
            )
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            anchor = Decimal(state.anchor_dec)
            mean_dec = anchor + (Decimal(state.shifted_sum_dec) / Decimal(state.count))
            var_dec = Decimal(state.centered_m2_dec) / Decimal(state.count)
            variance = max(0.0, float(var_dec))
            is_degenerate = variance <= self._variance_eps
            std_dev = 0.0 if is_degenerate else math.sqrt(variance)
            return TraitBaseline(
                trait_name=state.trait_name,
                count=state.count,
                anchor_shift=float(anchor),
                mean=float(mean_dec),
                variance=variance,
                std_dev=std_dev,
                min_val=float(Decimal(state.min_dec)),
                max_val=float(Decimal(state.max_dec)),
                is_degenerate=is_degenerate,
            )

    def fit_baselines_from_slices(
        self,
        plot_slices: Sequence[Sequence[PlotCandidate]],
    ) -> dict[str, TraitBaseline]:
        """Compute global trait baselines by merging per-slice shifted moment states."""
        merged_states: dict[str, ShiftedMomentState] = {}
        for trait in TRAIT_NAMES:
            acc_state = self.compute_moment_state(trait, ())
            for batch in plot_slices:
                vals = [float(getattr(plot, trait)) for plot in batch]
                part_state = self.compute_moment_state(trait, vals)
                acc_state = self.merge_moment_states(acc_state, part_state)
            merged_states[trait] = acc_state
        return {
            trait: self.finalize_baseline(merged_states[trait])
            for trait in TRAIT_NAMES
        }

    def _standardize_value(self, value: float, baseline: TraitBaseline) -> float:
        if baseline.is_degenerate or baseline.std_dev <= 0.0:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            diff = self._to_dec(value) - self._to_dec(baseline.mean)
            z_val = float(diff / self._to_dec(baseline.std_dev))
            return z_val if math.isfinite(z_val) else 0.0

    def align_plots(
        self,
        plots: Sequence[PlotCandidate],
        policy_version: int = 1,
        baselines: dict[str, TraitBaseline] | None = None,
        trait_weights: tuple[float, float, float, float] | None = None,
    ) -> MicroclimAlignReport:
        """Standardize active plots and emit freeze-safe suitability signals."""
        ordered = tuple(sorted(plots, key=lambda item: item.canonical_key()))
        active_weights = self._trait_weights if trait_weights is None else trait_weights
        if not ordered:
            empty_baselines = {
                trait: self.finalize_baseline(self.compute_moment_state(trait, ()))
                for trait in TRAIT_NAMES
            }
            return MicroclimAlignReport(
                policy_version=policy_version,
                active_count=0,
                baselines=empty_baselines,
                aligned=(),
                empty_nursery_fallback=True,
            )

        resolved_baselines = (
            self.fit_baselines_from_slices((ordered,))
            if baselines is None
            else baselines
        )

        aligned_vectors: list[AlignedPlotVector] = []
        for plot in ordered:
            z_ph = self._standardize_value(plot.soil_ph, resolved_baselines["soil_ph"])
            z_chill = self._standardize_value(plot.chill_hours, resolved_baselines["chill_hours"])
            z_canopy = self._standardize_value(plot.canopy_ratio, resolved_baselines["canopy_ratio"])
            z_drain = self._standardize_value(plot.drainage_idx, resolved_baselines["drainage_idx"])
            conf = self.safe_freeze_confidence(plot.frost_logit, self._min_confidence)
            raw_signal = (
                active_weights[0] * z_ph
                + active_weights[1] * z_chill
                + active_weights[2] * z_canopy
                + active_weights[3] * z_drain
            )
            suitability = raw_signal * conf
            aligned_vectors.append(
                AlignedPlotVector(
                    plot_id=plot.plot_id,
                    taxon_code=plot.taxon_code,
                    nursery_zone=plot.nursery_zone,
                    shard_id=plot.shard_id,
                    z_soil_ph=z_ph,
                    z_chill_hours=z_chill,
                    z_canopy_ratio=z_canopy,
                    z_drainage_idx=z_drain,
                    suitability_signal=suitability,
                    confidence_weight=conf,
                    priority_weight=plot.priority_weight,
                    frost_logit=plot.frost_logit,
                    policy_version=policy_version,
                )
            )

        return MicroclimAlignReport(
            policy_version=policy_version,
            active_count=len(aligned_vectors),
            baselines=resolved_baselines,
            aligned=tuple(aligned_vectors),
            empty_nursery_fallback=False,
        )
