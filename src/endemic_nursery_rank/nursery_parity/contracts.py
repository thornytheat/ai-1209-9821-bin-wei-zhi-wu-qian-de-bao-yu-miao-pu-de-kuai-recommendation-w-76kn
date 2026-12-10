"""Contracts for cross-topology parity checks, fault replay, and linear memory baselines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityCaseResult:
    """Comparison outcome for one batch/shard/order topology against full-batch reference."""

    mode: str
    active_count: int
    grand_score_dec: str
    weighted_mean_dec: str
    top_plot_ids: tuple[str, ...]
    reduction_digest: str
    matches_reference: bool
    max_abs_diff: float


@dataclass(frozen=True)
class ParitySuiteReport:
    """Aggregated equivalence verification across single, micro, full, shuffled, shard, padded modes."""

    reference_mode: str
    all_passed: bool
    cases: tuple[ParityCaseResult, ...]
    max_drift: float
    accum_weights_equal: bool


@dataclass(frozen=True)
class MemoryBaselineReport:
    """Peak memory scaling probe verifying O(N) footprint via tracemalloc."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    bytes_per_item_large: float
    scaling_ratio: float
    linear_memory_ok: bool


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined parity, stale-policy fencing, rollback isolation, retraction, and memory report."""

    parity_suite: ParitySuiteReport
    stale_accum_rejected: bool
    stale_frost_rejected: bool
    stale_db_lock_rejected: bool
    rollback_isolated: bool
    retraction_exact: bool
    memory_baseline: MemoryBaselineReport
    all_passed: bool
