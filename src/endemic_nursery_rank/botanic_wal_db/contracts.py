"""Data contracts and exceptions for the SQLite WAL nursery checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticLockConflictError(RuntimeError):
    """Raised when a write presents a stale policy_version under BEGIN IMMEDIATE."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a reused commit_key carries a conflicting payload hash."""


@dataclass(frozen=True)
class EpochCheckpoint:
    """Persisted nursery ranking epoch snapshot stored in botanic_epochs."""

    epoch_id: int
    policy_version: int
    parent_epoch_id: int
    status: str
    weights_json: str
    grand_score_dec: str
    reduction_digest: str
    note: str
    created_ts: int


@dataclass(frozen=True)
class PlotCommitRecord:
    """Idempotent nursery batch commit record stored in plot_commits."""

    commit_key: str
    epoch_id: int
    policy_version: int
    shard_ids_csv: str
    plot_count: int
    score_dec: str
    payload_hash: str
    status: str
    created_ts: int


@dataclass(frozen=True)
class FrostHoldRecord:
    """Persisted shard quarantine or attenuation hold stored in frost_holds."""

    hold_id: str
    epoch_id: int
    policy_version: int
    shard_id: str
    severity: str
    reason: str
    active: bool


@dataclass(frozen=True)
class CommitOutcome:
    """Result returned after committing or idempotently replaying a nursery batch."""

    commit_key: str
    epoch_id: int
    policy_version: int
    idempotent_replay: bool
    status: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Audit summary of rolling back the ledger to a historical epoch checkpoint."""

    rolled_back_from_epoch: int
    restored_epoch_id: int
    target_epoch_id: int
    new_policy_version: int
    invalidated_commit_keys: tuple[str, ...]
    released_hold_ids: tuple[str, ...]
    restored_weights_json: str


@dataclass(frozen=True)
class StoredCommitPayload:
    """Durable canonicalized plot payload required to replay a commit after restart."""

    commit_key: str
    plots_json: str
    micro_batch_size: int
    season_cutoff_ts: int
    plots_sha256: str
    created_ts: int


@dataclass(frozen=True)
class RetractionReceipt:
    """Immutable original result of a retraction, returned verbatim on idempotent retry."""

    commit_key: str
    epoch_id: int
    policy_version: int
    receipt: dict[str, Any]
    created_ts: int
