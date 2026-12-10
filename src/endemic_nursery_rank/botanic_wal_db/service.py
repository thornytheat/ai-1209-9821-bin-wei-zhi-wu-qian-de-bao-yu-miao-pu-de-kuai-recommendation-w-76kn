"""SQLite WAL ledger implementing optimistic concurrency, dedupe, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Sequence

from endemic_nursery_rank.frost_risk_guard.contracts import ShardRiskAssessment
from endemic_nursery_rank.site_score_accum.contracts import FeatureWeights

from .contracts import (
    CommitOutcome,
    EpochCheckpoint,
    FrostHoldRecord,
    IdempotencyConflictError,
    OptimisticLockConflictError,
    PlotCommitRecord,
    RetractionReceipt,
    RollbackOutcome,
    StoredCommitPayload,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS botanic_epochs (
    epoch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_version INTEGER NOT NULL UNIQUE,
    parent_epoch_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    weights_json TEXT NOT NULL,
    grand_score_dec TEXT NOT NULL,
    reduction_digest TEXT NOT NULL,
    note TEXT NOT NULL,
    created_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS plot_commits (
    commit_key TEXT PRIMARY KEY,
    epoch_id INTEGER NOT NULL,
    policy_version INTEGER NOT NULL,
    shard_ids_csv TEXT NOT NULL,
    plot_count INTEGER NOT NULL,
    score_dec TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    FOREIGN KEY (epoch_id) REFERENCES botanic_epochs(epoch_id)
);
CREATE TABLE IF NOT EXISTS frost_holds (
    hold_id TEXT PRIMARY KEY,
    epoch_id INTEGER NOT NULL,
    policy_version INTEGER NOT NULL,
    shard_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    reason TEXT NOT NULL,
    active INTEGER NOT NULL,
    FOREIGN KEY (epoch_id) REFERENCES botanic_epochs(epoch_id)
);
CREATE TABLE IF NOT EXISTS plot_commit_payloads (
    commit_key TEXT PRIMARY KEY,
    plots_json TEXT NOT NULL,
    micro_batch_size INTEGER NOT NULL,
    season_cutoff_ts INTEGER NOT NULL,
    plots_sha256 TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    FOREIGN KEY (commit_key) REFERENCES plot_commits(commit_key)
);
CREATE TABLE IF NOT EXISTS retraction_receipts (
    commit_key TEXT PRIMARY KEY,
    epoch_id INTEGER NOT NULL,
    policy_version INTEGER NOT NULL,
    receipt_json TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    FOREIGN KEY (commit_key) REFERENCES plot_commits(commit_key)
);
"""


class BotanicWalDbService:
    """Transactional SQLite WAL store for botanic_epochs, plot_commits, and frost_holds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        # A single connection is shared across the HTTP server's worker threads; serialize
        # every statement sequence so a reader can never interleave with a write transaction.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        self._ensure_genesis_epoch()

    def _ensure_genesis_epoch(self) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM botanic_epochs").fetchone()
        if row and int(row["cnt"]) > 0:
            return
        genesis = FeatureWeights(0.30, 0.25, 0.20, 0.25, policy_version=1, step_index=0)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO botanic_epochs (policy_version, parent_epoch_id, status, weights_json, "
                    "grand_score_dec, reduction_digest, note, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (1, 0, "active", genesis.to_json(), "0.000000000000000000", "genesis", "initial_nursery_baseline", int(time.time())),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_epoch(row: sqlite3.Row) -> EpochCheckpoint:
        return EpochCheckpoint(
            epoch_id=int(row["epoch_id"]),
            policy_version=int(row["policy_version"]),
            parent_epoch_id=int(row["parent_epoch_id"]),
            status=str(row["status"]),
            weights_json=str(row["weights_json"]),
            grand_score_dec=str(row["grand_score_dec"]),
            reduction_digest=str(row["reduction_digest"]),
            note=str(row["note"]),
            created_ts=int(row["created_ts"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> PlotCommitRecord:
        return PlotCommitRecord(
            str(row["commit_key"]), int(row["epoch_id"]), int(row["policy_version"]),
            str(row["shard_ids_csv"]), int(row["plot_count"]), str(row["score_dec"]),
            str(row["payload_hash"]), str(row["status"]), int(row["created_ts"]),
        )

    @staticmethod
    def _row_to_hold(row: sqlite3.Row) -> FrostHoldRecord:
        return FrostHoldRecord(
            str(row["hold_id"]), int(row["epoch_id"]), int(row["policy_version"]),
            str(row["shard_id"]), str(row["severity"]), str(row["reason"]), bool(row["active"]),
        )

    def _next_policy_version(self) -> int:
        row = self._conn.execute("SELECT MAX(policy_version) AS max_ver FROM botanic_epochs").fetchone()
        return int(row["max_ver"]) + 1

    def get_active_epoch(self) -> EpochCheckpoint:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM botanic_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            raise RuntimeError("No active epoch found in botanic_epochs")
        return self._row_to_epoch(row)

    def list_epochs(self) -> tuple[EpochCheckpoint, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM botanic_epochs ORDER BY epoch_id ASC").fetchall()
        return tuple(self._row_to_epoch(row) for row in rows)

    def list_commits(self, include_inactive: bool = True) -> tuple[PlotCommitRecord, ...]:
        where = "" if include_inactive else "WHERE status = 'committed' "
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM plot_commits {where}ORDER BY epoch_id ASC, commit_key ASC"
            ).fetchall()
        return tuple(self._row_to_commit(r) for r in rows)

    def get_commit(self, commit_key: str) -> PlotCommitRecord | None:
        """Return one commit record by key, or None when unknown."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM plot_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
        return None if row is None else self._row_to_commit(row)

    def list_active_holds(self) -> tuple[FrostHoldRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM frost_holds WHERE active = 1 ORDER BY epoch_id ASC, hold_id ASC"
            ).fetchall()
        return tuple(self._row_to_hold(r) for r in rows)

    def load_commit_payload(self, commit_key: str) -> StoredCommitPayload | None:
        """Load the durable canonical plot payload for a committed batch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM plot_commit_payloads WHERE commit_key = ?", (commit_key,)
            ).fetchone()
        if row is None:
            return None
        return StoredCommitPayload(
            commit_key=str(row["commit_key"]),
            plots_json=str(row["plots_json"]),
            micro_batch_size=int(row["micro_batch_size"]),
            season_cutoff_ts=int(row["season_cutoff_ts"]),
            plots_sha256=str(row["plots_sha256"]),
            created_ts=int(row["created_ts"]),
        )

    def get_retraction_receipt(self, commit_key: str) -> RetractionReceipt | None:
        """Load the immutable original retraction receipt for an already-retracted key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM retraction_receipts WHERE commit_key = ?", (commit_key,)
            ).fetchone()
        if row is None:
            return None
        return RetractionReceipt(
            commit_key=str(row["commit_key"]),
            epoch_id=int(row["epoch_id"]),
            policy_version=int(row["policy_version"]),
            receipt=json.loads(str(row["receipt_json"])),
            created_ts=int(row["created_ts"]),
        )

    def list_retraction_receipts(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT receipt_json FROM retraction_receipts ORDER BY epoch_id ASC"
            ).fetchall()
        return tuple(json.loads(str(r["receipt_json"])) for r in rows)

    def commit_batch(
        self,
        commit_key: str,
        expected_policy_version: int,
        payload_hash: str,
        shard_ids: Sequence[str],
        plot_count: int,
        grand_score_dec: str,
        reduction_digest: str,
        weights_json: str,
        assessments: Sequence[ShardRiskAssessment] = (),
        note: str = "micro_batch_commit",
        plots_payload_json: str | None = None,
        micro_batch_size: int | None = None,
        season_cutoff_ts: int | None = None,
        plots_sha256: str | None = None,
    ) -> CommitOutcome:
        """Atomically persist an idempotent batch commit under BEGIN IMMEDIATE locking."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM plot_commits WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) != payload_hash:
                        raise IdempotencyConflictError(
                            f"commit_key={commit_key} already committed with different payload_hash"
                        )
                    self._conn.execute("COMMIT")
                    return CommitOutcome(
                        commit_key, int(existing["epoch_id"]), int(existing["policy_version"]),
                        True, str(existing["status"]),
                    )

                active_row = self._conn.execute(
                    "SELECT * FROM botanic_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise RuntimeError("Missing active epoch during commit")
                current_ver = int(active_row["policy_version"])
                if expected_policy_version != current_ver:
                    raise OptimisticLockConflictError(
                        f"Optimistic lock failed: expected={expected_policy_version}, active={current_ver}"
                    )

                next_ver = self._next_policy_version()
                cur = self._conn.execute(
                    "INSERT INTO botanic_epochs (policy_version, parent_epoch_id, status, weights_json, "
                    "grand_score_dec, reduction_digest, note, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (next_ver, int(active_row["epoch_id"]), "active", weights_json, grand_score_dec, reduction_digest, note, now_ts),
                )
                new_epoch_id = int(cur.lastrowid)
                self._conn.execute(
                    "INSERT INTO plot_commits (commit_key, epoch_id, policy_version, shard_ids_csv, "
                    "plot_count, score_dec, payload_hash, status, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (commit_key, new_epoch_id, next_ver, ",".join(sorted(set(shard_ids))), int(plot_count), grand_score_dec, payload_hash, "committed", now_ts),
                )
                if plots_payload_json is not None:
                    self._conn.execute(
                        "INSERT INTO plot_commit_payloads (commit_key, plots_json, micro_batch_size, "
                        "season_cutoff_ts, plots_sha256, created_ts) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            commit_key,
                            plots_payload_json,
                            int(micro_batch_size if micro_batch_size is not None else 4),
                            int(season_cutoff_ts if season_cutoff_ts is not None else 0),
                            str(plots_sha256 or payload_hash),
                            now_ts,
                        ),
                    )
                for item in assessments:
                    if item.status in ("quarantined", "attenuated"):
                        self._conn.execute(
                            "INSERT INTO frost_holds (hold_id, epoch_id, policy_version, shard_id, severity, reason, active) "
                            "VALUES (?, ?, ?, ?, ?, ?, 1)",
                            (f"hold_{new_epoch_id}_{item.shard_id}", new_epoch_id, next_ver, item.shard_id, item.status, item.reason),
                        )
                self._conn.execute("COMMIT")
                return CommitOutcome(commit_key, new_epoch_id, next_ver, False, "committed")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_commit(
        self,
        commit_key: str,
        expected_policy_version: int,
        reconciled_score_dec: str,
        reconciled_digest: str,
        reconciled_weights_json: str,
    ) -> CommitOutcome:
        """Retract a late/invalid commit and record a reconciled epoch checkpoint."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = self._conn.execute(
                    "SELECT * FROM botanic_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise RuntimeError("No active epoch found")
                current_ver = int(active_row["policy_version"])
                if expected_policy_version != current_ver:
                    raise OptimisticLockConflictError(
                        f"Retraction lock failed: expected={expected_policy_version}, active={current_ver}"
                    )
                commit_row = self._conn.execute(
                    "SELECT * FROM plot_commits WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if commit_row is None:
                    raise KeyError(f"Unknown commit_key={commit_key}")
                if str(commit_row["status"]) == "retracted":
                    self._conn.execute("COMMIT")
                    return CommitOutcome(commit_key, int(active_row["epoch_id"]), current_ver, True, "retracted")

                next_ver = self._next_policy_version()
                self._conn.execute("UPDATE plot_commits SET status = 'retracted' WHERE commit_key = ?", (commit_key,))
                cur = self._conn.execute(
                    "INSERT INTO botanic_epochs (policy_version, parent_epoch_id, status, weights_json, "
                    "grand_score_dec, reduction_digest, note, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (next_ver, int(active_row["epoch_id"]), "active", reconciled_weights_json, reconciled_score_dec, reconciled_digest, f"retracted:{commit_key}", now_ts),
                )
                self._conn.execute("COMMIT")
                return CommitOutcome(commit_key, int(cur.lastrowid), next_ver, False, "retracted")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def publish_retraction(
        self,
        commit_key: str,
        expected_policy_version: int,
        reconciled_score_dec: str,
        reconciled_digest: str,
        reconciled_weights_json: str,
        receipt_payload: dict[str, Any],
        assessments: Sequence[tuple[str, ShardRiskAssessment]] = (),
        note: str | None = None,
    ) -> CommitOutcome:
        """Atomically publish a rebuilt retraction checkpoint with reconciled holds and receipt.

        The transaction re-reads the active version and the target status under ``BEGIN
        IMMEDIATE`` so commits that landed before the lock acquisition are included by the
        caller's replay while a concurrent writer that bumped the version is fenced out.
        Every previously active frost hold is superseded by the rebuilt hold set.
        """
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = self._conn.execute(
                    "SELECT * FROM botanic_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise RuntimeError("No active epoch found")
                current_ver = int(active_row["policy_version"])
                if expected_policy_version != current_ver:
                    raise OptimisticLockConflictError(
                        f"Retraction lock failed: expected={expected_policy_version}, active={current_ver}"
                    )
                commit_row = self._conn.execute(
                    "SELECT * FROM plot_commits WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if commit_row is None:
                    raise KeyError(f"Unknown commit_key={commit_key}")
                if str(commit_row["status"]) == "retracted":
                    self._conn.execute("COMMIT")
                    return CommitOutcome(commit_key, int(active_row["epoch_id"]), current_ver, True, "retracted")

                next_ver = self._next_policy_version()
                self._conn.execute(
                    "UPDATE plot_commits SET status = 'retracted' WHERE commit_key = ?", (commit_key,)
                )
                # The rebuilt state is the single authoritative effective view: retire all
                # stale holds (including holds produced by the retracted batch itself).
                self._conn.execute("UPDATE frost_holds SET active = 0 WHERE active = 1")
                cur = self._conn.execute(
                    "INSERT INTO botanic_epochs (policy_version, parent_epoch_id, status, weights_json, "
                    "grand_score_dec, reduction_digest, note, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        next_ver,
                        int(active_row["epoch_id"]),
                        "active",
                        reconciled_weights_json,
                        reconciled_score_dec,
                        reconciled_digest,
                        note or f"retracted:{commit_key}",
                        now_ts,
                    ),
                )
                new_epoch_id = int(cur.lastrowid)
                for seq, (source_commit_key, item) in enumerate(assessments):
                    if item.status not in ("quarantined", "attenuated"):
                        continue
                    hold_id = f"hold_{new_epoch_id}_{seq:05d}_{item.shard_id}"
                    self._conn.execute(
                        "INSERT INTO frost_holds (hold_id, epoch_id, policy_version, shard_id, severity, reason, active) "
                        "VALUES (?, ?, ?, ?, ?, ?, 1)",
                        (hold_id, new_epoch_id, next_ver, item.shard_id, item.status, item.reason),
                    )
                receipt_payload["epoch_id"] = new_epoch_id
                receipt_payload["policy_version"] = next_ver
                receipt_payload["idempotent_replay"] = False
                receipt_json = json.dumps(receipt_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                self._conn.execute(
                    "INSERT INTO retraction_receipts (commit_key, epoch_id, policy_version, receipt_json, created_ts) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (commit_key, new_epoch_id, next_ver, receipt_json, now_ts),
                )
                self._conn.execute("COMMIT")
                return CommitOutcome(commit_key, new_epoch_id, next_ver, False, "retracted")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_epoch(self, target_epoch_id: int, reason: str = "operator_rollback") -> RollbackOutcome:
        """Roll back later epochs/commits/holds and advance policy_version to fence stale writers."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM botanic_epochs WHERE epoch_id = ?", (target_epoch_id,)
                ).fetchone()
                if target is None:
                    raise KeyError(f"Unknown target_epoch_id={target_epoch_id}")
                active_row = self._conn.execute(
                    "SELECT * FROM botanic_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise RuntimeError("Missing active epoch")

                inv_commits = [
                    str(r["commit_key"])
                    for r in self._conn.execute(
                        "SELECT commit_key FROM plot_commits WHERE epoch_id > ? AND status = 'committed'",
                        (target_epoch_id,),
                    ).fetchall()
                ]
                rel_holds = [
                    str(r["hold_id"])
                    for r in self._conn.execute(
                        "SELECT hold_id FROM frost_holds WHERE epoch_id > ? AND active = 1",
                        (target_epoch_id,),
                    ).fetchall()
                ]

                self._conn.execute(
                    "UPDATE botanic_epochs SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'active'",
                    (target_epoch_id,),
                )
                self._conn.execute(
                    "UPDATE plot_commits SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'committed'",
                    (target_epoch_id,),
                )
                self._conn.execute(
                    "UPDATE frost_holds SET active = 0 WHERE epoch_id > ? AND active = 1",
                    (target_epoch_id,),
                )

                next_ver = self._next_policy_version()
                restored = FeatureWeights.from_json(str(target["weights_json"]))
                bumped = FeatureWeights(
                    restored.soil_ph_w, restored.chill_hours_w, restored.canopy_ratio_w,
                    restored.drainage_idx_w, policy_version=next_ver, step_index=restored.step_index,
                )
                cur = self._conn.execute(
                    "INSERT INTO botanic_epochs (policy_version, parent_epoch_id, status, weights_json, "
                    "grand_score_dec, reduction_digest, note, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (next_ver, target_epoch_id, "active", bumped.to_json(), str(target["grand_score_dec"]), str(target["reduction_digest"]), f"rollback_to_{target_epoch_id}:{reason}", now_ts),
                )
                self._conn.execute("COMMIT")
                return RollbackOutcome(
                    int(active_row["epoch_id"]), int(cur.lastrowid), target_epoch_id, next_ver,
                    tuple(sorted(inv_commits)), tuple(sorted(rel_holds)), bumped.to_json(),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
