"""SQLite WAL-backed Metadata Catalog for partition pruning and snapshot isolation."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence


def _to_blob(value: Any) -> bytes | None:
    """Normalize BloomFilter instances or byte-like objects to bytes for SQLite BLOB storage."""
    if value is None:
        return None
    if hasattr(value, "to_bytes") and callable(value.to_bytes):
        return value.to_bytes()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"Expected bytes-like object or BloomFilter, got {type(value).__name__}")


class MetadataCatalog:
    """Atomic metadata catalog backed by SQLite in WAL mode."""

    def __init__(self, db_path: str | Path = "storage/catalog.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Execute multiple catalog operations atomically inside a single transaction."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.rollback()
                raise
            else:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.commit()

    @contextmanager
    def _atomic_write(self) -> Iterator[None]:
        """Commit immediately unless already inside an outer transaction() block."""
        with self._lock:
            if self._tx_depth > 0:
                yield
            else:
                with self._conn:
                    yield

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS snapshots (
                        snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at_ts REAL,
                        description TEXT
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS partition_metadata (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        file_path TEXT,
                        snapshot_id INTEGER,
                        is_active INTEGER DEFAULT 1,
                        row_count INTEGER,
                        file_size_bytes INTEGER,
                        min_timestamp INTEGER,
                        max_timestamp INTEGER,
                        min_user_id INTEGER,
                        max_user_id INTEGER,
                        min_amount REAL,
                        max_amount REAL,
                        region_bloom BLOB,
                        status_bloom BLOB
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_partition_snapshot_active
                    ON partition_metadata (snapshot_id, is_active);
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS partition_retirements (
                        partition_id INTEGER PRIMARY KEY,
                        deactivated_snapshot_id INTEGER NOT NULL
                    );
                    """
                )

    def create_snapshot(self, description: str) -> int:
        """Create a new metadata snapshot and return its snapshot_id."""
        with self._atomic_write():
            cursor = self._conn.execute(
                "INSERT INTO snapshots (created_at_ts, description) VALUES (?, ?)",
                (time.time(), description),
            )
            return int(cursor.lastrowid)

    def register_partition(self, metadata: dict[str, Any]) -> int:
        """Register a partition's min/max statistics and Bloom filter BLOBs."""
        with self._atomic_write():
            snapshot_id = metadata.get("snapshot_id")
            if snapshot_id is None:
                row = self._conn.execute("SELECT MAX(snapshot_id) AS latest FROM snapshots").fetchone()
                if row is None or row["latest"] is None:
                    raise ValueError(
                        "Cannot register partition without snapshot_id when no snapshots exist."
                    )
                snapshot_id = int(row["latest"])

            is_active = metadata.get("is_active", 1)
            cursor = self._conn.execute(
                """
                INSERT INTO partition_metadata (
                    file_path,
                    snapshot_id,
                    is_active,
                    row_count,
                    file_size_bytes,
                    min_timestamp,
                    max_timestamp,
                    min_user_id,
                    max_user_id,
                    min_amount,
                    max_amount,
                    region_bloom,
                    status_bloom
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata["file_path"],
                    int(snapshot_id),
                    int(is_active),
                    metadata.get("row_count"),
                    metadata.get("file_size_bytes"),
                    metadata.get("min_timestamp"),
                    metadata.get("max_timestamp"),
                    metadata.get("min_user_id"),
                    metadata.get("max_user_id"),
                    metadata.get("min_amount"),
                    metadata.get("max_amount"),
                    _to_blob(metadata.get("region_bloom")),
                    _to_blob(metadata.get("status_bloom")),
                ),
            )
            return int(cursor.lastrowid)

    def deactivate_partitions(self, partition_ids: Sequence[int], snapshot_id: int) -> None:
        """Mark partitions inactive as of snapshot_id while preserving time-travel history."""
        ids = [int(pid) for pid in partition_ids]
        if not ids:
            return
        snap = int(snapshot_id)
        placeholders = ",".join("?" for _ in ids)
        with self._atomic_write():
            self._conn.execute(
                f"UPDATE partition_metadata SET is_active = 0 WHERE id IN ({placeholders})",
                ids,
            )
            self._conn.executemany(
                """
                INSERT INTO partition_retirements (partition_id, deactivated_snapshot_id)
                VALUES (?, ?)
                ON CONFLICT(partition_id) DO UPDATE SET
                    deactivated_snapshot_id = excluded.deactivated_snapshot_id
                """,
                [(pid, snap) for pid in ids],
            )

    def get_latest_snapshot_id(self) -> int | None:
        """Return the latest snapshot_id, or None if no snapshots exist."""
        with self._lock:
            row = self._conn.execute("SELECT MAX(snapshot_id) AS latest FROM snapshots").fetchone()
            if row is None or row["latest"] is None:
                return None
            return int(row["latest"])

    def list_snapshots(self) -> list[dict[str, Any]]:
        """Return all snapshots ordered from newest to oldest."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT snapshot_id, created_at_ts, description
                FROM snapshots
                ORDER BY snapshot_id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def get_active_partitions(self, snapshot_id: int | None = None) -> list[dict[str, Any]]:
        """Return active partitions visible as of snapshot_id (defaults to latest snapshot)."""
        with self._lock:
            target_snapshot_id = snapshot_id
            if target_snapshot_id is None:
                target_snapshot_id = self.get_latest_snapshot_id()
                if target_snapshot_id is None:
                    return []

            snap = int(target_snapshot_id)
            rows = self._conn.execute(
                """
                SELECT
                    p.id,
                    p.file_path,
                    p.snapshot_id,
                    1 AS is_active,
                    p.row_count,
                    p.file_size_bytes,
                    p.min_timestamp,
                    p.max_timestamp,
                    p.min_user_id,
                    p.max_user_id,
                    p.min_amount,
                    p.max_amount,
                    p.region_bloom,
                    p.status_bloom
                FROM partition_metadata p
                LEFT JOIN partition_retirements r ON r.partition_id = p.id
                WHERE p.snapshot_id <= ?
                  AND (
                      p.is_active = 1
                      OR (r.deactivated_snapshot_id IS NOT NULL AND r.deactivated_snapshot_id > ?)
                  )
                ORDER BY p.id ASC
                """,
                (snap, snap),
            ).fetchall()
            return [dict(row) for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "MetadataCatalog":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
