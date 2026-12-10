"""Unit tests for botanic_wal_db WAL checkpoint ledger, optimistic locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from endemic_nursery_rank.botanic_wal_db import (
    BotanicWalDbService,
    IdempotencyConflictError,
    OptimisticLockConflictError,
)
from endemic_nursery_rank.frost_risk_guard import ShardRiskAssessment
from endemic_nursery_rank.site_score_accum import FeatureWeights


def _weights_json(policy_version: int, step: int) -> str:
    return FeatureWeights(0.30, 0.25, 0.20, 0.25, policy_version, step).to_json()


class TestBotanicWalDb(unittest.TestCase):
    def test_wal_file_initialization_and_genesis_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "nursery.sqlite3")
            svc = BotanicWalDbService(db_file)
            try:
                active = svc.get_active_epoch()
                self.assertEqual(active.epoch_id, 1)
                self.assertEqual(active.policy_version, 1)
                self.assertEqual(active.status, "active")
            finally:
                svc.close()

    def test_idempotent_commit_replay_and_payload_hash_conflict(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            out1 = svc.commit_batch(
                commit_key="batch_01",
                expected_policy_version=1,
                payload_hash="hash_aaa",
                shard_ids=("s1", "s2"),
                plot_count=4,
                grand_score_dec="1.250000000000000000",
                reduction_digest="dig_aaa",
                weights_json=_weights_json(2, 1),
            )
            self.assertFalse(out1.idempotent_replay)
            self.assertEqual(out1.policy_version, 2)

            replay = svc.commit_batch(
                commit_key="batch_01",
                expected_policy_version=1,
                payload_hash="hash_aaa",
                shard_ids=("s1", "s2"),
                plot_count=4,
                grand_score_dec="1.250000000000000000",
                reduction_digest="dig_aaa",
                weights_json=_weights_json(2, 1),
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.epoch_id, out1.epoch_id)

            with self.assertRaises(IdempotencyConflictError):
                svc.commit_batch(
                    commit_key="batch_01",
                    expected_policy_version=2,
                    payload_hash="hash_different",
                    shard_ids=("s1",),
                    plot_count=1,
                    grand_score_dec="9.0",
                    reduction_digest="dig_bbb",
                    weights_json=_weights_json(3, 2),
                )
        finally:
            svc.close()

    def test_optimistic_lock_rejects_stale_policy_version(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            svc.commit_batch(
                commit_key="c1",
                expected_policy_version=1,
                payload_hash="h1",
                shard_ids=("s1",),
                plot_count=2,
                grand_score_dec="0.5",
                reduction_digest="d1",
                weights_json=_weights_json(2, 1),
            )
            with self.assertRaises(OptimisticLockConflictError):
                svc.commit_batch(
                    commit_key="c2_stale",
                    expected_policy_version=1,
                    payload_hash="h2",
                    shard_ids=("s1",),
                    plot_count=2,
                    grand_score_dec="0.6",
                    reduction_digest="d2",
                    weights_json=_weights_json(2, 1),
                )
        finally:
            svc.close()

    def test_frost_holds_recorded_and_released_on_rollback(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            risk = ShardRiskAssessment(
                shard_id="s_frost",
                plot_count=2,
                median_signal=-1.2,
                mean_frost_logit=-35.0,
                robust_deviation=6.1,
                status="quarantined",
                applied_multiplier=0.0,
                reason="extreme_frost_or_pathogen_logit",
            )
            svc.commit_batch(
                commit_key="c_frost",
                expected_policy_version=1,
                payload_hash="hf",
                shard_ids=("s_frost",),
                plot_count=2,
                grand_score_dec="0.0",
                reduction_digest="df",
                weights_json=_weights_json(2, 1),
                assessments=(risk,),
            )
            self.assertEqual(len(svc.list_active_holds()), 1)

            rb = svc.rollback_to_epoch(target_epoch_id=1, reason="clear_bad_shard")
            self.assertEqual(rb.new_policy_version, 3)
            self.assertEqual(rb.invalidated_commit_keys, ("c_frost",))
            self.assertEqual(len(rb.released_hold_ids), 1)
            self.assertEqual(svc.list_active_holds(), ())
        finally:
            svc.close()

    def test_retract_commit_marks_retracted_and_bumps_policy_version(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            out = svc.commit_batch(
                commit_key="late_c1",
                expected_policy_version=1,
                payload_hash="h_late",
                shard_ids=("s1",),
                plot_count=3,
                grand_score_dec="2.0",
                reduction_digest="d_late",
                weights_json=_weights_json(2, 1),
            )
            ret = svc.retract_commit(
                commit_key="late_c1",
                expected_policy_version=out.policy_version,
                reconciled_score_dec="0.000000000000000000",
                reconciled_digest="empty_rec",
                reconciled_weights_json=_weights_json(3, 1),
            )
            self.assertEqual(ret.status, "retracted")
            self.assertEqual(ret.policy_version, 3)
            self.assertEqual(svc.list_commits(include_inactive=False), ())
        finally:
            svc.close()

    def test_retract_idempotent_replay_and_unknown_commit_key(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            out = svc.commit_batch(
                commit_key="k1",
                expected_policy_version=1,
                payload_hash="h1",
                shard_ids=("s1",),
                plot_count=1,
                grand_score_dec="1.0",
                reduction_digest="d1",
                weights_json=_weights_json(2, 1),
            )
            r1 = svc.retract_commit("k1", out.policy_version, "0.0", "d0", _weights_json(3, 1))
            r2 = svc.retract_commit("k1", r1.policy_version, "0.0", "d0", _weights_json(3, 1))
            self.assertTrue(r2.idempotent_replay)
            with self.assertRaises(KeyError):
                svc.retract_commit("missing", r1.policy_version, "0.0", "d0", _weights_json(4, 1))
        finally:
            svc.close()

    def test_rollback_unknown_epoch_raises_key_error(self) -> None:
        svc = BotanicWalDbService(":memory:")
        try:
            with self.assertRaises(KeyError):
                svc.rollback_to_epoch(999, reason="invalid")
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
