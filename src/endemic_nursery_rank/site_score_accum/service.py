"""Micro-batch ranking gradient accumulation with L2 cap, season decay, and policy fencing."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from endemic_nursery_rank.microclim_align.contracts import AlignedPlotVector

from .contracts import (
    AccumConfig,
    AccumStepResult,
    FeatureWeights,
    MicroBatchGrad,
    PolicyVersionFenceError,
)

ACCUM_PRECISION = 30


class SiteScoreAccumService:
    """Accumulates micro-batch ranking gradients deterministically with policy version fencing."""

    def __init__(
        self,
        initial_weights: FeatureWeights | None = None,
        config: AccumConfig | None = None,
    ) -> None:
        self._config = AccumConfig() if config is None else config
        if self._config.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if self._config.max_l2_norm <= 0.0:
            raise ValueError("max_l2_norm must be positive")
        if not (0.0 < self._config.season_decay <= 1.0):
            raise ValueError("season_decay must be in (0, 1]")

        self._weights = (
            FeatureWeights(
                soil_ph_w=0.30,
                chill_hours_w=0.25,
                canopy_ratio_w=0.20,
                drainage_idx_w=0.25,
                policy_version=1,
                step_index=0,
            )
            if initial_weights is None
            else initial_weights
        )
        self._active_policy_version = self._weights.policy_version
        self._buffer_dec: list[Decimal] = [Decimal(0), Decimal(0), Decimal(0), Decimal(0)]
        self._buffered_samples: int = 0
        self._buffered_batches: list[str] = []

    @property
    def active_policy_version(self) -> int:
        return self._active_policy_version

    @property
    def current_weights(self) -> FeatureWeights:
        return self._weights

    @property
    def buffered_samples(self) -> int:
        return self._buffered_samples

    @staticmethod
    def _safe_l2_norm(vec: tuple[float, float, float, float]) -> float:
        """Compute L2 norm with max-abs rescaling so large gradients never overflow."""
        max_abs = max(abs(x) for x in vec)
        if max_abs == 0.0:
            return 0.0
        scaled_sq = sum((x / max_abs) ** 2 for x in vec)
        return max_abs * math.sqrt(scaled_sq)

    def effective_learning_rate(self, step_index: int | None = None) -> float:
        """Compute season-decayed learning rate for the given optimization step."""
        idx = self._weights.step_index if step_index is None else step_index
        decayed = self._config.base_lr * (self._config.season_decay ** max(0, idx))
        return max(self._config.min_lr, decayed)

    def compute_microbatch_gradient(
        self,
        batch_key: str,
        aligned_plots: Sequence[AlignedPlotVector],
        policy_version: int,
        target_suitability: float = 0.75,
    ) -> MicroBatchGrad:
        """Compute summed per-plot suitability ranking gradient in exact Decimal."""
        if policy_version != self._active_policy_version:
            raise PolicyVersionFenceError(
                f"Stale gradient policy_version={policy_version}, "
                f"expected active_policy_version={self._active_policy_version}"
            )
        ordered = sorted(aligned_plots, key=lambda item: item.plot_id)
        if not ordered:
            return MicroBatchGrad(
                batch_key=batch_key,
                policy_version=policy_version,
                sample_count=0,
                grad_sum_vec=(0.0, 0.0, 0.0, 0.0),
                shard_ids=(),
            )
        with localcontext() as ctx:
            ctx.prec = ACCUM_PRECISION
            sums = [Decimal(0), Decimal(0), Decimal(0), Decimal(0)]
            target_d = Decimal(repr(target_suitability))
            shard_ids: set[str] = set()
            for vec in ordered:
                shard_ids.add(vec.shard_id)
                pred_d = Decimal(repr(vec.suitability_signal))
                err_d = target_d - pred_d
                scale_d = err_d * Decimal(repr(vec.confidence_weight)) * Decimal(repr(vec.priority_weight))
                traits = vec.trait_tuple()
                for idx in range(4):
                    sums[idx] += scale_d * Decimal(repr(traits[idx]))
            return MicroBatchGrad(
                batch_key=batch_key,
                policy_version=policy_version,
                sample_count=len(ordered),
                grad_sum_vec=(
                    float(sums[0]),
                    float(sums[1]),
                    float(sums[2]),
                    float(sums[3]),
                ),
                shard_ids=tuple(sorted(shard_ids)),
            )

    def accumulate(self, micro_grad: MicroBatchGrad) -> int:
        """Add one fenced micro-batch gradient sum to the internal exact accumulator."""
        if micro_grad.policy_version != self._active_policy_version:
            raise PolicyVersionFenceError(
                f"Rejected micro-batch {micro_grad.batch_key}: "
                f"policy_version={micro_grad.policy_version} != {self._active_policy_version}"
            )
        if micro_grad.sample_count < 0:
            raise ValueError("sample_count must be >= 0")
        if micro_grad.sample_count == 0:
            return self._buffered_samples
        if not all(math.isfinite(val) for val in micro_grad.grad_sum_vec):
            raise ValueError("Non-finite gradient detected in micro-batch")

        with localcontext() as ctx:
            ctx.prec = ACCUM_PRECISION
            for idx in range(4):
                self._buffer_dec[idx] += Decimal(repr(micro_grad.grad_sum_vec[idx]))
        self._buffered_samples += micro_grad.sample_count
        self._buffered_batches.append(micro_grad.batch_key)
        return self._buffered_samples

    def flush_step(self) -> AccumStepResult:
        """Average buffered gradients, apply L2 norm cap and season-decayed update."""
        if self._buffered_samples <= 0:
            return AccumStepResult(
                policy_version=self._active_policy_version,
                step_index=self._weights.step_index,
                accumulated_samples=0,
                raw_l2_norm=0.0,
                clipped_l2_norm=0.0,
                was_clipped=False,
                effective_lr=self.effective_learning_rate(),
                weights=self._weights,
            )

        with localcontext() as ctx:
            ctx.prec = ACCUM_PRECISION
            denom = Decimal(self._buffered_samples)
            mean_grad = tuple(float(val / denom) for val in self._buffer_dec)

        raw_norm = self._safe_l2_norm(mean_grad)
        was_clipped = raw_norm > self._config.max_l2_norm
        if was_clipped and raw_norm > 0.0:
            scale = self._config.max_l2_norm / raw_norm
            applied_grad = tuple(val * scale for val in mean_grad)
            clipped_norm = self._safe_l2_norm(applied_grad)
        else:
            applied_grad = mean_grad
            clipped_norm = raw_norm

        lr = self.effective_learning_rate()
        prev = self._weights.as_tuple()
        raw_next = [
            max(self._config.weight_floor, min(self._config.weight_ceil, prev[i] + lr * applied_grad[i]))
            for i in range(4)
        ]
        norm_sum = sum(raw_next)
        if norm_sum <= 0.0:
            normalized = (0.25, 0.25, 0.25, 0.25)
        else:
            normalized = tuple(val / norm_sum for val in raw_next)

        next_step = self._weights.step_index + 1
        samples_used = self._buffered_samples
        self._weights = FeatureWeights(
            soil_ph_w=round(normalized[0], 10),
            chill_hours_w=round(normalized[1], 10),
            canopy_ratio_w=round(normalized[2], 10),
            drainage_idx_w=round(normalized[3], 10),
            policy_version=self._active_policy_version,
            step_index=next_step,
        )
        self.clear_buffer()
        return AccumStepResult(
            policy_version=self._active_policy_version,
            step_index=next_step,
            accumulated_samples=samples_used,
            raw_l2_norm=raw_norm,
            clipped_l2_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            weights=self._weights,
        )

    def clear_buffer(self) -> None:
        """Discard partial micro-batch gradient buffers without changing weights."""
        self._buffer_dec = [Decimal(0), Decimal(0), Decimal(0), Decimal(0)]
        self._buffered_samples = 0
        self._buffered_batches = []

    def reset_to_checkpoint(
        self,
        checkpoint_weights: FeatureWeights,
        new_policy_version: int,
    ) -> FeatureWeights:
        """Restore weights under a bumped policy version and purge stale partial buffers."""
        if new_policy_version <= self._active_policy_version:
            raise ValueError("new_policy_version must strictly increase on rollback")
        self.clear_buffer()
        self._active_policy_version = new_policy_version
        self._weights = FeatureWeights(
            soil_ph_w=checkpoint_weights.soil_ph_w,
            chill_hours_w=checkpoint_weights.chill_hours_w,
            canopy_ratio_w=checkpoint_weights.canopy_ratio_w,
            drainage_idx_w=checkpoint_weights.drainage_idx_w,
            policy_version=new_policy_version,
            step_index=checkpoint_weights.step_index,
        )
        return self._weights
