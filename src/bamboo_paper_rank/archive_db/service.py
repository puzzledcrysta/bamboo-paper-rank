"""SQLite WAL storage service with version pinning, optimistic locking, and rollback isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable

from .contracts import (
    CommitLogEntry,
    OptimisticLockError,
    ProfileNotFoundError,
    QuarantinedLotRecord,
    RankerCheckpoint,
    RankProfile,
    RollbackLogEntry,
    RollbackResult,
    StaleCheckpointError,
)

DEFAULT_MEANS: tuple[float, ...] = (1.45, 26.5, 24.0, 2.15, 7.8, 3.2)
DEFAULT_SCALES: tuple[float, ...] = (0.35, 5.2, 6.5, 0.45, 0.55, 2.4)
DEFAULT_OFFSETS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
DEFAULT_WEIGHTS: tuple[float, ...] = (-0.42, -0.25, -0.30, 0.55, 0.48, -0.85)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS db_state_meta (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), revision INTEGER NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS rank_profile_versions (
    profile_version INTEGER PRIMARY KEY, feature_means_json TEXT NOT NULL, feature_scales_json TEXT NOT NULL,
    feature_offsets_json TEXT NOT NULL, ph_min REAL NOT NULL, ph_max REAL NOT NULL, delta_e_cap REAL NOT NULL,
    is_active INTEGER NOT NULL, revision INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ranker_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, profile_version INTEGER NOT NULL, step_index INTEGER NOT NULL,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, learning_rate REAL NOT NULL, digest TEXT NOT NULL,
    is_active INTEGER NOT NULL, created_at REAL NOT NULL,
    FOREIGN KEY (profile_version) REFERENCES rank_profile_versions(profile_version));
CREATE TABLE IF NOT EXISTS query_commit_log (
    commit_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, profile_version INTEGER NOT NULL,
    checkpoint_id TEXT NOT NULL, expected_revision INTEGER NOT NULL, status TEXT NOT NULL,
    summary_json TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS quarantined_lots (
    quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, folio_query_id TEXT NOT NULL,
    mill_lot_id TEXT NOT NULL, reason_code TEXT NOT NULL, severity TEXT NOT NULL,
    alkaline_ph REAL NOT NULL, cie_lab_delta_e REAL NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS rollback_log (
    rollback_id INTEGER PRIMARY KEY AUTOINCREMENT, previous_profile_version INTEGER NOT NULL,
    previous_checkpoint_id TEXT NOT NULL, active_profile_version INTEGER NOT NULL,
    active_checkpoint_id TEXT NOT NULL, reason TEXT NOT NULL, revision INTEGER NOT NULL,
    created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_ckpt_profile_step ON ranker_checkpoints(profile_version, step_index DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_commit_created ON query_commit_log(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_profile_active ON rank_profile_versions(is_active) WHERE is_active = 1;
CREATE INDEX IF NOT EXISTS idx_ckpt_active ON ranker_checkpoints(is_active) WHERE is_active = 1;
"""


def build_default_profile(profile_version: int = 1, revision: int = 1) -> RankProfile:
    """Create a domain-calibrated default rare-book bamboo paper normalization profile."""
    return RankProfile(
        profile_version=profile_version,
        feature_means=DEFAULT_MEANS,
        feature_scales=DEFAULT_SCALES,
        feature_offsets=DEFAULT_OFFSETS,
        revision=revision,
        created_at=time.time(),
    )


def compute_weights_digest(weights: tuple[float, ...], bias: float, profile_version: int) -> str:
    """Compute a stable SHA-256 hex digest for model parameters."""
    payload = {
        "profile_version": int(profile_version),
        "weights": [round(float(w), 12) for w in weights],
        "bias": round(float(bias), 12),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


class ArchiveDbService:
    """Thread-safe SQLite WAL repository for profiles, checkpoints, commits, and quarantines."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=3000")
            self._conn.executescript(_SCHEMA_SQL)
        self._seed_defaults_if_empty()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _seed_defaults_if_empty(self) -> None:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM rank_profile_versions").fetchone()
            if row and int(row["c"]) > 0:
                return
            now = time.time()
            prof = build_default_profile(1, 1)
            digest = compute_weights_digest(DEFAULT_WEIGHTS, 6.2, 1)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("INSERT INTO db_state_meta VALUES (1, 1, ?)", (now,))
                self._conn.execute(
                    "INSERT INTO rank_profile_versions VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1, ?)",
                    (1, json.dumps(list(prof.feature_means)), json.dumps(list(prof.feature_scales)),
                     json.dumps(list(prof.feature_offsets)), prof.ph_min, prof.ph_max, prof.delta_e_cap, now),
                )
                self._conn.execute(
                    "INSERT INTO ranker_checkpoints VALUES (?, 1, 0, ?, 6.2, 0.05, ?, 1, ?)",
                    ("ckpt-init-v1", json.dumps(list(DEFAULT_WEIGHTS)), digest, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _rev(self) -> int:
        row = self._conn.execute("SELECT revision FROM db_state_meta WHERE singleton_id = 1").fetchone()
        return int(row["revision"]) if row else 0

    def get_current_revision(self) -> int:
        with self._lock:
            return self._rev()

    def _to_profile(self, r: sqlite3.Row) -> RankProfile:
        return RankProfile(
            int(r["profile_version"]), tuple(json.loads(r["feature_means_json"])),
            tuple(json.loads(r["feature_scales_json"])), tuple(json.loads(r["feature_offsets_json"])),
            float(r["ph_min"]), float(r["ph_max"]), float(r["delta_e_cap"]),
            bool(r["is_active"]), int(r["revision"]), float(r["created_at"]),
        )

    def _to_ckpt(self, r: sqlite3.Row) -> RankerCheckpoint:
        return RankerCheckpoint(
            str(r["checkpoint_id"]), int(r["profile_version"]), int(r["step_index"]),
            tuple(json.loads(r["weights_json"])), float(r["bias"]), float(r["learning_rate"]),
            str(r["digest"]), bool(r["is_active"]), float(r["created_at"]),
        )

    def _to_commit(self, r: sqlite3.Row) -> CommitLogEntry:
        return CommitLogEntry(
            str(r["commit_key"]), str(r["batch_id"]), int(r["profile_version"]), str(r["checkpoint_id"]),
            int(r["expected_revision"]), str(r["status"]), json.loads(r["summary_json"]), float(r["created_at"]),
        )

    def get_active_profile(self) -> RankProfile:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rank_profile_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise ProfileNotFoundError("No active rank profile found")
            return self._to_profile(row)

    def get_profile(self, profile_version: int) -> RankProfile:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rank_profile_versions WHERE profile_version = ?", (int(profile_version),)
            ).fetchone()
            if row is None:
                raise ProfileNotFoundError(f"Profile version {profile_version} does not exist")
            return self._to_profile(row)

    def list_profiles(self) -> list[RankProfile]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rank_profile_versions ORDER BY profile_version ASC").fetchall()
            return [self._to_profile(r) for r in rows]

    def get_active_checkpoint(self) -> RankerCheckpoint:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ranker_checkpoints WHERE is_active = 1 "
                "ORDER BY step_index DESC, created_at DESC, checkpoint_id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise ProfileNotFoundError("No active ranker checkpoint found")
            return self._to_ckpt(row)

    def get_checkpoint_for_profile(self, profile_version: int) -> RankerCheckpoint:
        """Return the most advanced checkpoint for a pinned profile in a single indexed query.

        Deterministic on (step_index DESC, created_at DESC, checkpoint_id DESC) so ties no longer
        depend on insertion/row order, and O(log n) instead of materializing every checkpoint.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ranker_checkpoints WHERE profile_version = ? "
                "ORDER BY step_index DESC, created_at DESC, checkpoint_id DESC LIMIT 1",
                (int(profile_version),),
            ).fetchone()
            if row is None:
                raise ProfileNotFoundError(f"No checkpoint exists for profile version {profile_version}")
            return self._to_ckpt(row)

    def list_checkpoints(self) -> list[RankerCheckpoint]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ranker_checkpoints "
                "ORDER BY created_at ASC, step_index ASC, checkpoint_id ASC"
            ).fetchall()
            return [self._to_ckpt(r) for r in rows]

    def publish_profile_version(
        self,
        feature_means: tuple[float, ...],
        feature_scales: tuple[float, ...],
        feature_offsets: tuple[float, ...] = DEFAULT_OFFSETS,
        ph_min: float = 6.5,
        ph_max: float = 9.5,
        delta_e_cap: float = 12.0,
        expected_revision: int | None = None,
        initial_weights: tuple[float, ...] | None = None,
        initial_bias: float | None = None,
    ) -> RankProfile:
        """Atomically publish and activate a new profile version with optimistic locking."""
        with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._rev()
                if expected_revision is not None and expected_revision != cur_rev:
                    raise OptimisticLockError(expected_revision, cur_rev)
                next_rev = cur_rev + 1
                next_ver = int(self._conn.execute("SELECT COALESCE(MAX(profile_version), 0) FROM rank_profile_versions").fetchone()[0]) + 1
                prev = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()
                weights = initial_weights or (tuple(json.loads(prev["weights_json"])) if prev else DEFAULT_WEIGHTS)
                bias = float(initial_bias) if initial_bias is not None else (float(prev["bias"]) if prev else 6.2)
                step_idx = int(prev["step_index"]) if prev else 0
                lr = float(prev["learning_rate"]) if prev else 0.05

                self._conn.execute("UPDATE rank_profile_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO rank_profile_versions VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                    (next_ver, json.dumps(list(feature_means)), json.dumps(list(feature_scales)),
                     json.dumps(list(feature_offsets)), float(ph_min), float(ph_max), float(delta_e_cap), next_rev, now),
                )
                ckpt_id = f"ckpt-profile-v{next_ver}-r{next_rev}"
                digest = compute_weights_digest(weights, bias, next_ver)
                self._conn.execute("UPDATE ranker_checkpoints SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO ranker_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (ckpt_id, next_ver, step_idx, json.dumps(list(weights)), bias, lr, digest, now),
                )
                self._conn.execute("UPDATE db_state_meta SET revision = ?, updated_at = ? WHERE singleton_id = 1", (next_rev, now))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_profile(next_ver)

    def get_commit_entry(self, commit_key: str) -> CommitLogEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM query_commit_log WHERE commit_key = ?", (commit_key,)).fetchone()
            return self._to_commit(row) if row is not None else None

    def commit_ranker_update(
        self,
        *,
        commit_key: str,
        batch_id: str,
        profile_version: int,
        checkpoint: RankerCheckpoint | None,
        expected_revision: int | None,
        status: str,
        summary: dict[str, object],
        quarantined_lots: Iterable[QuarantinedLotRecord] = (),
    ) -> tuple[CommitLogEntry, bool, int]:
        """Atomically persist checkpoint, commit log, and quarantined lots with idempotency."""
        with self._lock:
            existing = self.get_commit_entry(commit_key)
            if existing is not None:
                return existing, True, self._rev()
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._rev()
                if expected_revision is not None and expected_revision != cur_rev:
                    raise OptimisticLockError(expected_revision, cur_rev)
                if not self._conn.execute("SELECT 1 FROM rank_profile_versions WHERE profile_version = ?", (int(profile_version),)).fetchone():
                    raise ProfileNotFoundError(f"Profile version {profile_version} not found")
                next_rev = cur_rev
                if checkpoint is not None and status == "COMMITTED":
                    active_row = self._conn.execute(
                        "SELECT profile_version FROM rank_profile_versions WHERE is_active = 1 LIMIT 1"
                    ).fetchone()
                    active_version = int(active_row["profile_version"]) if active_row else -1
                    if int(checkpoint.profile_version) != active_version:
                        # A concurrent rollback changed the effective profile after this request
                        # pinned its version. Activating the in-flight checkpoint here would leave
                        # the rolled-back profile active while swapping in stale weights, so the
                        # write is refused rather than silently corrupting the effective version.
                        raise StaleCheckpointError(int(checkpoint.profile_version), active_version)
                    next_rev = cur_rev + 1
                    self._conn.execute("UPDATE ranker_checkpoints SET is_active = 0 WHERE is_active = 1")
                    self._conn.execute(
                        "INSERT INTO ranker_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                        (checkpoint.checkpoint_id, checkpoint.profile_version, checkpoint.step_index,
                         json.dumps(list(checkpoint.weights)), checkpoint.bias, checkpoint.learning_rate, checkpoint.digest, now),
                    )
                    self._conn.execute("UPDATE db_state_meta SET revision = ?, updated_at = ? WHERE singleton_id = 1", (next_rev, now))
                    active_ckpt_id = checkpoint.checkpoint_id
                else:
                    cur = self._conn.execute(
                        "SELECT checkpoint_id FROM ranker_checkpoints WHERE is_active = 1 "
                        "ORDER BY step_index DESC, created_at DESC, checkpoint_id DESC LIMIT 1"
                    ).fetchone()
                    active_ckpt_id = str(cur["checkpoint_id"]) if cur else ""
                for lot in quarantined_lots:
                    self._conn.execute(
                        "INSERT INTO quarantined_lots (batch_id, folio_query_id, mill_lot_id, reason_code, severity, alkaline_ph, cie_lab_delta_e, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (lot.batch_id, lot.folio_query_id, lot.mill_lot_id, lot.reason_code, lot.severity, float(lot.alkaline_ph), float(lot.cie_lab_delta_e), now),
                    )
                self._conn.execute(
                    "INSERT INTO query_commit_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (commit_key, batch_id, int(profile_version), active_ckpt_id, cur_rev if expected_revision is None else int(expected_revision), status, json.dumps(summary, sort_keys=True), now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            entry = self.get_commit_entry(commit_key)
            assert entry is not None
            return entry, False, next_rev

    def rollback_to_version(
        self,
        target_profile_version: int,
        target_checkpoint_id: str | None = None,
        reason: str = "manual rollback",
        simulate_failure: bool = False,
    ) -> RollbackResult:
        """Atomically roll back active profile and checkpoint with strict rollback isolation."""
        with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prev_row = self._conn.execute("SELECT profile_version FROM rank_profile_versions WHERE is_active = 1 LIMIT 1").fetchone()
                prev_ver = int(prev_row["profile_version"]) if prev_row else 0
                prev_ckpt_row = self._conn.execute(
                    "SELECT checkpoint_id FROM ranker_checkpoints WHERE is_active = 1 "
                    "ORDER BY step_index DESC, created_at DESC, checkpoint_id DESC LIMIT 1"
                ).fetchone()
                prev_ckpt_id = str(prev_ckpt_row["checkpoint_id"]) if prev_ckpt_row else ""
                if not self._conn.execute("SELECT 1 FROM rank_profile_versions WHERE profile_version = ?", (int(target_profile_version),)).fetchone():
                    raise ProfileNotFoundError(f"Target profile version {target_profile_version} missing")
                if target_checkpoint_id:
                    ckpt_row = self._conn.execute(
                        "SELECT checkpoint_id, profile_version FROM ranker_checkpoints WHERE checkpoint_id = ?", (target_checkpoint_id,)
                    ).fetchone()
                    if ckpt_row is None or int(ckpt_row["profile_version"]) != int(target_profile_version):
                        raise ProfileNotFoundError(f"Checkpoint {target_checkpoint_id} does not belong to profile v{target_profile_version}")
                else:
                    ckpt_row = self._conn.execute(
                        "SELECT checkpoint_id FROM ranker_checkpoints WHERE profile_version = ? "
                        "ORDER BY step_index DESC, created_at DESC, checkpoint_id DESC LIMIT 1",
                        (int(target_profile_version),),
                    ).fetchone()
                    if ckpt_row is None:
                        raise ProfileNotFoundError(f"No checkpoint exists for profile version {target_profile_version}")
                chosen_ckpt = str(ckpt_row["checkpoint_id"])
                next_rev = self._rev() + 1
                self._conn.execute("UPDATE rank_profile_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute("UPDATE rank_profile_versions SET is_active = 1 WHERE profile_version = ?", (int(target_profile_version),))
                if simulate_failure:
                    raise RuntimeError("Simulated mid-rollback storage fault")
                self._conn.execute("UPDATE ranker_checkpoints SET is_active = 0 WHERE is_active = 1")
                self._conn.execute("UPDATE ranker_checkpoints SET is_active = 1 WHERE checkpoint_id = ?", (chosen_ckpt,))
                self._conn.execute("UPDATE db_state_meta SET revision = ?, updated_at = ? WHERE singleton_id = 1", (next_rev, now))
                # Persist the rollback reason in the same atomic transaction so reconciliation can
                # always attribute a version change to its cause instead of losing it with the POST.
                self._conn.execute(
                    "INSERT INTO rollback_log (previous_profile_version, previous_checkpoint_id, "
                    "active_profile_version, active_checkpoint_id, reason, revision, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (prev_ver, prev_ckpt_id, int(target_profile_version), chosen_ckpt, str(reason), next_rev, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return RollbackResult(prev_ver, int(target_profile_version), chosen_ckpt, next_rev, reason)

    def list_rollback_events(self, limit: int = 20) -> list[RollbackLogEntry]:
        """Return persisted rollback reconciliation records, most recent first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rollback_log ORDER BY rollback_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [
                RollbackLogEntry(
                    int(r["rollback_id"]), int(r["previous_profile_version"]), str(r["previous_checkpoint_id"]),
                    int(r["active_profile_version"]), str(r["active_checkpoint_id"]), str(r["reason"]),
                    int(r["revision"]), float(r["created_at"]),
                )
                for r in rows
            ]

    def list_recent_commits(self, limit: int = 20) -> list[CommitLogEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM query_commit_log ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._to_commit(r) for r in rows]

    def list_quarantined_lots(self, limit: int = 50) -> list[QuarantinedLotRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantined_lots ORDER BY quarantine_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [
                QuarantinedLotRecord(
                    str(r["batch_id"]), str(r["folio_query_id"]), str(r["mill_lot_id"]), str(r["reason_code"]),
                    str(r["severity"]), float(r["alkaline_ph"]), float(r["cie_lab_delta_e"]), float(r["created_at"]),
                )
                for r in rows
            ]
